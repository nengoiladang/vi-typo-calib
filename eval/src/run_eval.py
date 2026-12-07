"""Resumable Belebele log-prob evaluation: one (config_id, seed, condition, split) run per call."""

from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # deterministic cuBLAS; set before CUDA init

import argparse
import importlib.metadata
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.src.data_belebele import CONDITIONS, load_split  # noqa: E402
from eval.src.prompt import chat_template_sha256, compute_prompt_hash, load_config  # noqa: E402
from eval.src.scoring import score_items  # noqa: E402
from vi_typo_calib.data import digest, file_digest, write_json  # noqa: E402


def library_versions() -> dict[str, str | None]:
    out = {}
    for name in ("torch", "transformers", "tokenizers", "safetensors", "accelerate", "autoawq",
                 "llmcompressor", "compressed-tensors", "pandas", "pyarrow", "PyYAML"):
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


def load_model(cfg: dict, config_id: str, checkpoint: str | None, device: str):
    """FP16 reference (pinned revision) or a 4-bit checkpoint from TV3. Returns (tokenizer, model, meta)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    m = cfg["model"]
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"{device} requested but CUDA is unavailable")
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.manual_seed(2026)
    fp16 = config_id == "fp16"
    path = checkpoint or (cfg["checkpoints"]["fp16"] if fp16 else cfg["checkpoints"]["trial_4bit"])
    if not path:
        raise ValueError(f"No checkpoint for {config_id!r}: pass --checkpoint (TODO: chờ TV3)")
    pin = {"revision": m["revision"]} if (fp16 and not Path(path).exists()) else {}
    try:
        tok = AutoTokenizer.from_pretrained(path, trust_remote_code=False, **pin)
    except Exception:   # a quantized folder may lack tokenizer files: same pinned tokenizer as FP16
        tok = AutoTokenizer.from_pretrained(m["model_id"], revision=m["revision"], trust_remote_code=False)
    tok.padding_side = m["padding_side"]
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    if fp16:
        model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float16, attn_implementation=m["attn_implementation"],
                                                     use_safetensors=True, trust_remote_code=False, **pin).to(device)
    else:
        kwargs: dict[str, Any] = {"torch_dtype": "auto", "trust_remote_code": False}
        if device.startswith("cuda"):
            kwargs["device_map"] = device
        model = AutoModelForCausalLM.from_pretrained(path, **kwargs)
        if not device.startswith("cuda"):
            model = model.to(device)
    model.eval()
    model.requires_grad_(False)
    commit = getattr(model.config, "_commit_hash", None)
    if fp16 and commit and commit.lower() != m["revision"].lower():
        raise ValueError(f"loaded revision {commit} != pinned {m['revision']}")
    qc = getattr(model.config, "quantization_config", None)
    dtypes = sorted({str(p.dtype).replace("torch.", "") for p in model.parameters() if p.is_floating_point()})
    meta = {"model_id": m["model_id"], "model_revision": commit or m["revision"] if fp16 else (commit or "unpinned-checkpoint"),
            "checkpoint_path": str(path), "backend": "transformers", "dtype": ",".join(dtypes),
            "quantization_config": (qc.to_dict() if hasattr(qc, "to_dict") else qc), "synthetic_run": False,
            "chat_template_sha256": chat_template_sha256(tok), "tokenizer_class": type(tok).__name__}
    if fp16 and meta["dtype"] != "float16":
        raise ValueError(f"FP16 run has parameter dtypes {meta['dtype']}")
    return tok, model, meta


def run_key(config_id: str, seed: int, condition: str, split: str, smoke: bool = False) -> str:
    return f"{config_id}__seed-{seed}__{condition}__{split}" + ("__smoke" if smoke else "")


def read_done(jsonl: Path) -> tuple[list[dict], bool]:
    """Rows already written. A truncated FINAL line (hard-killed session) is dropped; anything else is an error."""
    if not jsonl.exists():
        return [], False
    raw = jsonl.read_bytes().decode("utf-8")
    lines = raw.split("\n")
    recovered = False
    if lines and lines[-1] != "":              # no trailing newline => last line may be half written
        try:
            json.loads(lines[-1])
        except ValueError:
            lines = lines[:-1]
            recovered = True
            jsonl.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    rows = [json.loads(l) for l in lines if l.strip()]
    return rows, recovered


def identity_of(cfg, args, items, backend_meta, prompt_hash, data_sha, summary) -> dict:
    return {"protocol_version": cfg["protocol_version"], "config_id": args.config_id, "seed": args.seed,
            "condition": args.condition, "split": args.split, "prompt_hash": prompt_hash, "data_sha256": data_sha,
            "item_ids_sha256": digest([i["item_id"] for i in items]),
            "checkpoint_path": backend_meta["checkpoint_path"], "model_revision": backend_meta["model_revision"],
            "synthetic_run": backend_meta["synthetic_run"], "tv2_data_status": summary.get("tv2_version_status"),
            "split_status": summary.get("split_status")}


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description="TV4 Belebele evaluation (log-prob of A/B/C/D)")
    ap.add_argument("--config_id", required=True)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--condition", required=True, choices=CONDITIONS)
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--config", default=str(ROOT / "eval" / "config" / "eval.yaml"))
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--revision", default=None, help="override pinned model revision in eval.yaml")
    ap.add_argument("--device", default=None)
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--allow_test", action="store_true")
    ap.add_argument("--output_dir", default=None)
    ap.add_argument("--smoke", action="store_true", help="toy CPU backend: plumbing test only, not a result")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    if args.revision:
        cfg["model"]["revision"] = args.revision
    ev = cfg["evaluation"]
    if args.config_id not in ev["config_ids"]:
        raise ValueError(f"config_id must be one of {ev['config_ids']}")
    if args.split == "test" and not (ev["allow_test_eval"] and args.allow_test):
        raise PermissionError("TEST split is locked (allow_test_eval=false). Only dev until the day-14 freeze.")
    if args.config_id == "fp16":
        ref = ev["fp16_reference_seed"]
        if args.seed not in (None, ref):
            raise ValueError(f"fp16 has ONE shared reference run (seed={ref}); got --seed {args.seed}")
        args.seed = ref
    else:
        if args.seed not in ev["seeds"]:
            raise ValueError(f"--seed must be one of {ev['seeds']} for {args.config_id}")

    parquet = Path(args.dataset or ROOT / cfg["data"]["parquet"])
    items = load_split(parquet, args.split, args.condition, args.limit)
    summary_path = parquet.with_name("split_summary.json")
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    if args.smoke:
        from eval.src.smoke_backend import make_smoke_backend
        tok, model, bmeta = make_smoke_backend(items, cfg)
        device = "cpu"
    else:
        tok, model, bmeta = load_model(cfg, args.config_id, args.checkpoint, device)

    phash = compute_prompt_hash(cfg)
    out_dir = Path(args.output_dir or ROOT / cfg["paths"]["per_item"])
    out_dir.mkdir(parents=True, exist_ok=True)
    key = run_key(args.config_id, args.seed, args.condition, args.split, args.smoke)
    jsonl, csv, meta_path = out_dir / f"{key}.jsonl", out_dir / f"{key}.csv", out_dir / f"{key}.meta.json"
    ident = identity_of(cfg, args, items, bmeta, phash, file_digest(parquet), summary)

    done, recovered = [], False
    if meta_path.exists() or jsonl.exists():
        if not args.resume:
            raise FileExistsError(f"{key} already exists in {out_dir}; use --resume or a new --output_dir")
        if not meta_path.exists():
            raise FileNotFoundError(f"cannot resume {key}: {meta_path.name} missing")
        old = json.loads(meta_path.read_text(encoding="utf-8"))
        for k, v in ident.items():
            if old.get(k) != v:
                raise ValueError(f"resume refused: {k} changed ({old.get(k)!r} -> {v!r}); use a new output dir")
        done, recovered = read_done(jsonl)
        if old.get("status") == "complete" and {r["item_id"] for r in done} == {i["item_id"] for i in items}:
            print(json.dumps({"status": "already_complete", "run": key, "n_items": len(done)}))
            return old
    expected = {i["item_id"] for i in items}
    done_ids = {r["item_id"] for r in done}
    if not done_ids <= expected or len(done_ids) != len(done):
        raise ValueError("saved rows are duplicated or not part of this item set")
    todo = [i for i in items if i["item_id"] not in done_ids]

    use_cuda = device.startswith("cuda") and torch.cuda.is_available()
    bs = int(args.batch_size or cfg["scoring"]["batch_size"])
    meta = {**ident, "model_id": bmeta["model_id"], "backend": bmeta["backend"], "dtype": bmeta["dtype"],
            "quantization_config": bmeta["quantization_config"], "chat_template_sha256": bmeta["chat_template_sha256"],
            "padding_side": getattr(tok, "padding_side", cfg["model"]["padding_side"]), "batch_size": bs,
            "max_input_tokens": cfg["model"]["max_input_tokens"], "device": device,
            "gpu": torch.cuda.get_device_name(device) if use_cuda else "CPU",
            "gpu_vram_total_mb": round(torch.cuda.get_device_properties(device).total_memory / 2**20, 1) if use_cuda else None,
            "libraries": library_versions(), "python": platform.python_version(), "platform": platform.platform(),
            "recovered_partial_line": recovered, "resumed_rows": len(done),
            "started_at_utc": datetime.now(timezone.utc).isoformat(), "status": "running"}
    write_json(meta_path, meta)
    if use_cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    new: list[dict] = []
    with jsonl.open("a", encoding="utf-8", newline="\n") as stream:
        def flush(recs):
            for r in recs:
                stream.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            new.extend(recs)
        try:
            score_items(todo, model, tok, cfg, device=device, prompt_hash=phash, config_id=args.config_id,
                        seed=args.seed, condition=args.condition, batch_size=bs, on_batch=flush)
        except BaseException:
            meta.update(status="interrupted")
            write_json(meta_path, meta)
            raise
    if use_cuda:
        torch.cuda.synchronize(device)
    rows = sorted(done + new, key=lambda r: r["item_id"])
    pd.DataFrame(rows).to_csv(csv, index=False, encoding="utf-8-sig")
    acc = sum(r["correct"] for r in rows) / len(rows)
    meta.update(status="complete", finished_at_utc=datetime.now(timezone.utc).isoformat(),
                elapsed_seconds=round(time.perf_counter() - t0, 3), n_items=len(rows), accuracy=acc,
                n_truncated=sum(r["truncated"] for r in rows),
                peak_vram_allocated_mb=round(torch.cuda.max_memory_allocated(device) / 2**20, 1) if use_cuda else None,
                jsonl_sha256=file_digest(jsonl), csv_sha256=file_digest(csv))
    write_json(meta_path, meta)
    result = {"status": "complete", "run": key, "n_items": len(rows), "accuracy": round(acc, 4),
              "synthetic_run": bmeta["synthetic_run"]}
    print(json.dumps(result, ensure_ascii=False))
    return meta


if __name__ == "__main__":
    main()
