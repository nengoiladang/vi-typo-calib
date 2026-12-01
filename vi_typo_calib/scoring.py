"""Causal, continuation-only NLL with per-example means and resumable output."""

from __future__ import annotations

import csv
import importlib.metadata
import json
import math
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

from .data import NOISE_TYPES, VARIANTS, digest, file_digest, prepare_candidate, read_jsonl, write_json


def make_batch(examples, pad_token_id: int, device="cpu"):
    import torch

    if not examples or any(not prefix or not target for prefix, target in examples):
        raise ValueError("Each sequence needs a nonempty prefix and target")
    width = max(len(prefix) + len(target) for prefix, target in examples)
    ids = torch.full((len(examples), width), pad_token_id, dtype=torch.long, device=device)
    attention = torch.zeros_like(ids)
    labels = torch.full_like(ids, -100)
    for index, (prefix, target) in enumerate(examples):
        end = len(prefix) + len(target)
        ids[index, :end] = torch.tensor(prefix + target, device=device)
        attention[index, :end] = 1
        labels[index, len(prefix):end] = torch.tensor(target, device=device)
    return {"input_ids": ids, "attention_mask": attention}, labels


def continuation_nll(logits, labels):
    """logits at prefix_length-1 predict the FIRST target token (causal shift)."""
    import torch
    import torch.nn.functional as functional

    if logits.ndim != 3 or tuple(logits.shape[:2]) != tuple(labels.shape):
        raise ValueError("Logits and labels must have matching batch/sequence dimensions")
    targets = labels[:, 1:]
    valid = targets != -100
    counts = valid.sum(dim=1)
    if (counts == 0).any():
        raise ValueError("Every sequence must have at least one predicted target")
    # Convert only supervised positions to float32, avoiding full B x L x V upcasting.
    losses = functional.cross_entropy(logits[:, :-1, :][valid].float(), targets[valid], reduction="none")
    if not torch.isfinite(losses).all():
        raise ValueError("Non-finite continuation loss")
    sums = torch.zeros(labels.shape[0], dtype=torch.float32, device=logits.device)
    sums.scatter_add_(0, valid.nonzero(as_tuple=True)[0], losses)
    return sums / counts, counts


def score_candidate(prepared: dict, model, pad_token_id: int, batch_size: int, device: str) -> dict:
    import torch

    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    model.eval()
    losses = {}
    with torch.inference_mode():
        for start in range(0, len(VARIANTS), batch_size):
            names = VARIANTS[start:start + batch_size]
            examples = [(prepared["token_ids"][name][:prepared["prefix_lengths"][name]],
                         prepared["target_ids"]) for name in names]
            inputs, labels = make_batch(examples, pad_token_id, device)
            output = model(**inputs, use_cache=False)
            means, counts = continuation_nll(output.logits, labels)
            if counts.tolist() != [len(prepared["target_ids"])] * len(names):
                raise ValueError("Mask audit failed: supervised token count differs from t")
            losses.update(zip(names, means.cpu().tolist()))
    return {**prepared, "losses": losses,
            "sensitivity": {name: losses[name] - losses["clean"] for name in NOISE_TYPES},
            "n_target_tokens": len(prepared["target_ids"])}


def runtime_metadata() -> dict:
    versions = {}
    for name in ("torch", "transformers", "tokenizers", "safetensors"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {"python": platform.python_version(), "platform": platform.platform(), "libraries": versions}


def validate_score_row(row: dict, run_id: str) -> None:
    if row.get("run_id") != run_id:
        raise ValueError("Score row belongs to another run")
    if row.get("row_sha256") != digest({k: v for k, v in row.items() if k != "row_sha256"}):
        raise ValueError(f"{row.get('id')}: score row checksum mismatch")
    for name in VARIANTS:
        if not math.isfinite(row["losses"][name]):
            raise ValueError("Non-finite loss in saved row")
        start = row["prefix_lengths"][name]
        if start < 1 or row["token_ids"][name][start:] != row["target_ids"]:
            raise ValueError("Saved continuation IDs are inconsistent")
    if row["n_target_tokens"] != len(row["target_ids"]):
        raise ValueError("Saved target token count mismatch")
    for name in NOISE_TYPES:
        if row["sensitivity"][name] != row["losses"][name] - row["losses"]["clean"]:
            raise ValueError("Saved sensitivity is not noisy NLL minus clean NLL")


def write_score_csv(path: Path, rows: list[dict]) -> None:
    columns = ["id", "document_id", "source", "stratum", "synthetic", "run_id", "n_target_tokens",
               "target_sha256", "loss_clean", "loss_strip_diacritics", "loss_swap_adjacent",
               "sensitivity_strip_diacritics", "sensitivity_swap_adjacent"]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            values = {key: row[key] for key in columns if key in row}
            values.update({f"loss_{name}": row["losses"][name] for name in VARIANTS})
            values.update({f"sensitivity_{name}": row["sensitivity"][name] for name in NOISE_TYPES})
            writer.writerow(values)


def score_to_directory(rows, tokenizer, model, model_metadata, config, output_dir,
                       *, input_sha256, exclusion_sha256=None, device="cpu", resume=False):
    import torch

    output = Path(output_dir)
    identity = {
        "schema_version": 1, "config": config, "model": model_metadata,
        "input_sha256": input_sha256, "exclusion_sha256": exclusion_sha256,
        "candidate_ids": sorted(row["id"] for row in rows),
        "runtime": runtime_metadata(), "device": device,
        "scoring_code_sha256": digest({name: file_digest(Path(__file__).with_name(name))
                                       for name in ("data.py", "scoring.py", "models.py", "smoke.py")}),
    }
    run_id = digest(identity)
    metadata_path, scores_path = output / "run.json", output / "scores.jsonl"
    prepared = [prepare_candidate(row, tokenizer, config) for row in sorted(rows, key=lambda x: x["id"])]
    completed = []
    sessions = []
    if output.exists() and any(output.iterdir()):
        if not resume:
            raise ValueError(f"{output} is not empty; use --resume with the identical input/configuration")
        if not metadata_path.exists():
            raise ValueError("Cannot resume without run.json")
        old = json.loads(metadata_path.read_text(encoding="utf-8"))
        if old["run_id"] != run_id:
            raise ValueError("Resume refused: input/config/model/runtime changed; use a new output directory")
        sessions = old.get("sessions", [])
        if scores_path.exists() and scores_path.stat().st_size:
            completed = read_jsonl(scores_path)
        expected = {item["id"]: item for item in prepared}
        ids = set()
        for row in completed:
            validate_score_row(row, run_id)
            if row["id"] in ids or row["id"] not in expected:
                raise ValueError("Duplicate or unexpected saved candidate")
            if any(row.get(key) != value for key, value in expected[row["id"]].items()):
                raise ValueError("Saved score does not match prepared candidate")
            ids.add(row["id"])
        if old.get("status") == "complete":
            load_score_run(output)
            return old
    output.mkdir(parents=True, exist_ok=True)
    metadata = {**identity, "run_id": run_id, "status": "running", "sessions": sessions,
                "synthetic_run": model_metadata.get("synthetic", False) or any(r["synthetic"] for r in rows)}
    write_json(metadata_path, metadata)
    done = {row["id"] for row in completed}
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    started_at = datetime.now(timezone.utc).isoformat()
    started = time.perf_counter()
    finished = False
    try:
        with scores_path.open("a", encoding="utf-8", newline="\n") as stream:
            for item in prepared:
                if item["id"] in done:
                    continue
                row = score_candidate(item, model, tokenizer.pad_token_id, config["batch_size"], device)
                row["run_id"] = run_id
                row["row_sha256"] = digest(row)
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()
                completed.append(row)
                print(f"Scored {len(completed)}/{len(prepared)}: {item['id']}", flush=True)
        finished = True
    finally:
        if device.startswith("cuda"):
            torch.cuda.synchronize(device)
        sessions.append({"started_at_utc": started_at, "scoring_seconds": time.perf_counter() - started,
                         "new_candidates": len(completed) - len(done), "finished": finished,
                         "peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.startswith("cuda") else None})
        metadata.update(status="running" if finished else "interrupted", sessions=sessions)
        write_json(metadata_path, metadata)
    completed.sort(key=lambda x: x["id"])
    write_score_csv(output / "scores.csv", completed)
    metadata.update(status="complete", scored_candidates=len(completed),
                    scores_sha256=file_digest(scores_path), sessions=sessions)
    write_json(metadata_path, metadata)
    return metadata


def load_score_run(directory) -> tuple[dict, list[dict]]:
    path = Path(directory)
    metadata = json.loads((path / "run.json").read_text(encoding="utf-8"))
    if metadata.get("status") != "complete":
        raise ValueError("Scoring is incomplete; finish/resume scoring before selection")
    if file_digest(path / "scores.jsonl") != metadata["scores_sha256"]:
        raise ValueError("Score file checksum mismatch")
    rows = read_jsonl(path / "scores.jsonl")
    if len(rows) != metadata["scored_candidates"] or sorted(r["id"] for r in rows) != metadata["candidate_ids"]:
        raise ValueError("Score IDs are incomplete or duplicated")
    for row in rows:
        validate_score_row(row, metadata["run_id"])
    return metadata, rows
