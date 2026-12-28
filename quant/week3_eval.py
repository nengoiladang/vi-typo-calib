"""TV3 production sweep. Use the TV4 scorer for every test slot and keep INV/DIR separate."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import math
from pathlib import Path
import subprocess
import sys
import time
from zipfile import ZIP_DEFLATED, ZipFile

from eval.src.data_belebele import check_dataset, load_split, sha256_text
from eval.src.paired_metrics import tokenize_questions
from eval.src.prompt import load_config
from eval.src.qa_checks import run as qa_checks
from eval.src.run_eval import load_model, run_key, validate_saved_rows
from eval.src.scoring import score_items
from eval.src.stats_bootstrap import discover_completed_runs, run_bootstrap_analysis, write_bootstrap_csv
from eval.src.week3_protocol import COUNTS, settings
from quant.week3 import DEVICE, METHODS, MODELS, PLAN_NAME, ROOT, check_plan, gpu_info, read
from vi_typo_calib.data import VARIANTS, digest, file_digest, read_jsonl, write_json

JOBS = {"F": ("fp16", 0), **{k+str(seed): (v, seed) for seed in (17, 42, 2026) for k, v in METHODS.items()}}
STAGES = ("S17", "S42", "S2026")
CONFIG = ROOT / "eval/config/eval_test.yaml"
PARQUET = ROOT / "eval/data/belebele_vie.parquet"
BEHAVIOR = ROOT / "data/tv2/week2/behavioral_inputs.jsonl"
KINDS = (*VARIANTS, "directional")


def codes(until):
    if until not in STAGES:
        raise ValueError("Expected S17, S42 or S2026")
    return list(JOBS)[:list(JOBS).index(until)+1]


def execution_id(plan, policy):
    sources = ["quant/week3_eval.py", "eval/src/week3_protocol.py", "eval/src/stats_bootstrap.py",
               "eval/src/paired_metrics.py", "eval/src/qa_checks.py", "vi_typo_calib/week1.py"]
    return digest([plan, policy, {s: (ROOT / s).read_text(encoding="utf-8") for s in sources}])


def behavior_items():
    rows = read_jsonl(BEHAVIOR)
    groups = {q["group_id"] for q in rows}
    if (len(groups) != 20 or len(rows) != 80 or len({q["item_id"] for q in rows}) != 80
            or {(q["group_id"], q["condition"]) for q in rows} != {(g, k) for g in groups for k in KINDS}):
        raise ValueError("Incomplete behavioral set")
    return {kind: [dict(q, split="behavioral", passage_id=q["group_id"],
                        question_variant_hash=sha256_text(q["question"]))
                   for q in rows if q["condition"] == kind] for kind in KINDS}


def preflight(plan, cfg, tokenizer):
    check_plan(plan, load_config(), read(ROOT / "configs/day14_protocol.json"))
    summary = check_dataset(PARQUET, ROOT / cfg["data"]["tv2_dir"])
    items = {k: load_split(PARQUET, "test", k) for k in VARIANTS}
    common = set.intersection(*({q["item_id"] for q in group} for group in items.values()))
    if (summary["tv2_version_status"] != "frozen" or summary["parquet_sha256"] != plan["parquet_sha256"]
            or {k: len(v) for k, v in items.items()} != COUNTS or len(common) != 701):
        raise ValueError("Test release, denominator or common ID mismatch")
    features, sha = tokenize_questions(items, tokenizer)
    behavior_items()
    return dict(test_counts=COUNTS, common_ids=len(common), tokenizer_sha256=sha, tir_pairs=len(features),
                test_predictions=sum(COUNTS.values())*len(JOBS), behavioral_predictions=80*len(MODELS))


def find_weights(inputs, plan, until):
    refs = plan["checkpoints"]
    wanted = {refs[c]["run_id"]: c for c in codes(until) if c != "F"}
    found = {}
    for path in sorted(inputs.rglob("run_meta.json")):
        folder = path.parent / "checkpoint"
        if not (folder / "model.safetensors").is_file():
            continue
        meta = read(path)
        code = wanted.get(meta.get("run_id"))
        if not code or meta.get("status") != "complete":
            continue
        if (code in found or any(meta.get(k) != v for k, v in refs[code].items())
                or meta["model_revision"] != plan["model"]["revision"]
                or meta["model_id"] != plan["model"]["model_id"]
                or not all(meta["reload_verification"][k] for k in
                           ("reload_verified", "finite_logits", "compressed_w4a16_verified"))):
            raise ValueError(f"Duplicate or invalid production weights for {code}: {path}")
        found[code] = folder
    missing = set(wanted.values()) - found.keys()
    if missing:
        raise FileNotFoundError(f"Thiếu {sorted(missing)}. Gắn Output đầy đủ của notebook TV3 tuần 2.")
    return found


def check_model(plan, code, meta):
    method, seed = JOBS[code]
    ref = plan["checkpoints"].get(code, {})
    expected = dict(model_id=plan["model"]["model_id"], model_revision=plan["model"]["revision"],
                    config_id=method, seed=seed, synthetic_run=False, trial_run=False,
                    quant_run_id=ref.get("run_id"), calibration_seed=seed or None,
                    checkpoint_files_sha256=ref.get("checkpoint_files_sha256"),
                    dtype="bfloat16" if seed else "float16", backend="transformers", device=DEVICE,
                    prompt_hash=plan["prompt_hash"], **plan["tokenizer"])
    for key, value in expected.items():
        if key not in meta or meta[key] != value:
            raise ValueError(f"Wrong {key} for {code}")


def score_behavior(plan, cfg, code, checkpoint, path):
    method, seed = MODELS[code]
    env = gpu_info()
    tok, model, meta = load_model(cfg, method, str(checkpoint) if checkpoint else None, DEVICE)
    info = dict(meta, **env, config_id=method, seed=seed, device=DEVICE, prompt_hash=plan["prompt_hash"])
    check_model(plan, code, info)
    rows = []
    start = time.perf_counter()
    for kind, items in behavior_items().items():
        rows.extend(score_items(items, model, tok, cfg, device=DEVICE, prompt_hash=plan["prompt_hash"],
                                config_id=method, seed=seed, condition=kind))
    result = dict(info, rows=rows, inputs_sha256=file_digest(BEHAVIOR), elapsed_seconds=time.perf_counter()-start)
    check_behavior(plan, code, result)
    write_json(path, result)


def check_behavior(plan, code, result):
    check_model(plan, code, result)
    if result["inputs_sha256"] != file_digest(BEHAVIOR) or len(result["rows"]) != 80:
        raise ValueError("Behavioral inputs or predictions changed")
    correct = {}
    for kind, items in behavior_items().items():
        rows = [r for r in result["rows"] if r["condition"] == kind]
        validate_saved_rows(rows, items, dict(result, condition=kind))
        if len(rows) != len(items):
            raise ValueError("Incomplete behavioral condition")
        correct[kind] = {r["passage_id"] for r in rows if r["correct"]}
    return [dict(code=code, metric="DIR" if k == "directional" else "INV", condition=k,
                 n_groups=20, both_correct=len(correct["clean"] & correct[k]),
                 rate=len(correct["clean"] & correct[k])/20) for k in KINDS[1:]]


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def validate(folder, plan, cfg, until, export):
    """Run again on CPU after download. Ignore any provided aggregates and derive them from raw rows."""
    chosen = codes(until)
    per = folder / "per_item"
    tables, metas, _ = discover_completed_runs(per, PARQUET, cfg, split="test")
    if set(tables) != {(*JOBS[c], k) for c in chosen for k in VARIANTS}:
        raise ValueError("Unexpected or incomplete test matrix")
    costs = []
    for code in chosen:
        for kind in VARIANTS:
            key = (*JOBS[code], kind)
            m = metas[key]
            check_model(plan, code, m)
            if (m["n_items"] != COUNTS[kind] or m["tv2_data_status"] != "frozen" or m["n_truncated"] != 0
                    or m["batch_size"] != cfg["scoring"]["batch_size"] or not 0 < m["elapsed_seconds"] < math.inf
                    or not 0 < m["peak_vram_allocated_mb"] < math.inf or m["gpu"] == "CPU"
                    or not math.isclose(m["accuracy"], float(tables[key].correct.mean()))):
                raise ValueError(f"Unexpected test metadata for {code}/{kind}")
            costs.append(dict(code=code, condition=kind, **{k: m[k] for k in (
                "n_items", "gpu", "dtype", "backend", "resumed_rows", "elapsed_seconds",
                "peak_vram_allocated_mb", "quant_run_id", "jsonl_sha256")}))
    qa = qa_checks(per, PARQUET, cfg, "test")
    if not qa["ok"] or qa["common_ids_across_conditions"] != 701 or qa["n_runs"] != len(tables):
        raise ValueError("TV4 test QA failed: " + str([c for c in qa["checks"] if not c["ok"]][:3]))
    aux = [row for c in MODELS for row in check_behavior(plan, c, read(folder/"behavioral"/f"{c}.json"))]
    export.mkdir(parents=True, exist_ok=True)
    write_json(export/"qa_test.json", qa)
    write_csv(export/"inference.csv", costs)
    write_csv(export/"behavioral.csv", aux)
    return dict(runs=len(tables), predictions=sum(map(len, tables.values())), behavioral_predictions=320,
                qa_checks=len(qa["checks"]), common_ids=701)


def statistics(per, cfg, out):
    out.mkdir(parents=True, exist_ok=True)
    report = run_bootstrap_analysis(per, PARQUET, cfg, split="test", paired_csv=out/"pairs__test.csv")
    if (not report["matrix_complete"] or report["paired"]["G"] is None
            or any("H1b_spearman" not in report["paired"]["by_error"][k] for k in VARIANTS[1:])):
        raise ValueError("Incomplete final test bootstrap")
    write_json(out/"bootstrap__test.json", report)
    write_bootstrap_csv(out/"bootstrap__test.csv", report)


def arguments(code, kind, path, out):
    method, seed = JOBS[code]
    args = ["-m", "eval.src.run_eval", "--config", str(CONFIG), "--config_id", method,
            "--seed", str(seed), "--condition", kind, "--split", "test", "--allow_test",
            "--device", DEVICE, "--resume", "--output_dir", str(out/"per_item")]
    if path:
        args += ["--checkpoint", str(path)]
    return args


def files_for(code, kind):
    if kind == "behavioral":
        return [f"behavioral/{code}.json"]
    stem = run_key(*JOBS[code], kind, "test")
    return ["per_item/" + stem + ext for ext in (".jsonl", ".csv", ".meta.json")]


def record_step(state, out, code, kind, args, plan):
    key = f"{code}.{kind}"
    files = files_for(code, kind)
    progress = out / "progress.json"
    if key in state["completed"]:
        if state["completed"][key] != {f: file_digest(out/f) for f in files}:
            raise ValueError(f"Changed completed files: {key}")
        return
    state.update(status="running", current=key)
    write_json(progress, state)
    print(f"{key} · {len(state['completed'])} bước đã xong", flush=True)
    log = out/"logs"/f"{key}.log"
    start = time.perf_counter()
    attempt = dict(step=key, started_at=datetime.now(timezone.utc).isoformat())
    with log.open("a", encoding="utf-8") as stream:
        rc = subprocess.call([sys.executable, "-u", *args], cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
    state["attempts"].append(dict(attempt, wall_seconds=time.perf_counter()-start, returncode=rc))
    if rc:
        state.update(status="interrupted")
        write_json(progress, state)
        raise RuntimeError(f"{log}\n{log.read_text(encoding='utf-8', errors='replace')[-2000:]}")
    meta = read(out/files[-1])
    if kind == "behavioral":
        check_behavior(plan, code, meta)
    else:
        check_model(plan, code, meta)
        if (meta["status"] != "complete" or meta["split"] != "test" or meta["condition"] != kind
                or meta["n_items"] != COUNTS[kind] or meta["n_truncated"] != 0
                or meta["jsonl_sha256"] != file_digest(out/files[0]) or meta["csv_sha256"] != file_digest(out/files[1])):
            raise ValueError(f"Invalid evaluation output: {key}")
    state["completed"][key] = {f: file_digest(out/f) for f in files}
    state.update(current=None)
    write_json(progress, state)


def archive(out, stage=None):
    # Retain each verified seed boundary even if the next stage or bootstrap fails.
    suffix = f"_{stage}" if stage else ""
    path = out.parent / (out.name + suffix + ".zip")
    tmp = path.with_suffix(".tmp")
    with ZipFile(tmp, "w", ZIP_DEFLATED) as z:
        for p in sorted(out.rglob("*")):
            if p.is_file() and p.suffix in {".json", ".jsonl", ".csv", ".txt", ".log", ".yaml"}:
                z.write(p, p.relative_to(out).as_posix())
    with ZipFile(tmp) as z:
        if z.testzip():
            raise ValueError("Corrupt test export")
    tmp.replace(path)
    print(path, file_digest(path), flush=True)


def run(plan, policy, cfg, inputs, out, until):
    paths = find_weights(inputs, plan, until)
    env = gpu_info()
    marker = out / "progress.json"
    run_id = execution_id(plan, policy)
    if marker.exists():
        state = read(marker)
        if (state["execution_id"] != run_id or state["libraries"] != env["libraries"]
                or state["gpu"] != env["gpu"] or state["cuda"] != env["cuda"]
                or STAGES.index(state["target"]) > STAGES.index(until)):
            raise ValueError("Source, GPU, libraries or requested stage incompatible with previous session")
    else:
        if out.exists() and any(out.iterdir()):
            raise FileExistsError("Use an empty output folder or an intact previous session")
        state = dict(execution_id=run_id, completed={}, attempts=[], sessions=[], status="starting",
                     libraries=env["libraries"], gpu=env["gpu"], cuda=env["cuda"])
    state.update(target=until)
    state["sessions"].append(dict(env, started_at=datetime.now(timezone.utc).isoformat()))
    write_json(marker, state)
    (out/"logs").mkdir(exist_ok=True)
    (out/"packages.txt").write_text(subprocess.check_output(
        [sys.executable, "-m", "pip", "list", "--format=freeze"], text=True), encoding="utf-8")
    write_json(out/"authorization.json", policy["test_decision"])
    (out/"eval_test.yaml").write_bytes(CONFIG.read_bytes())
    (out/"input_checksums.txt").write_bytes((ROOT/"SHA256SUMS").read_bytes())
    resume_step = state.get("current")
    for code in codes(until):
        path = paths.get(code)
        for kind in VARIANTS:
            record_step(state, out, code, kind, arguments(code, kind, path, out), plan)
        if code in MODELS:
            args = ["-m", "quant.week3_eval", "--allow_test", "--behavior", code, "--output", str(out)]
            if path:
                args += ["--checkpoint", str(path)]
            record_step(state, out, code, "behavioral", args, plan)
        if code in STAGES:
            # A resumed folder can contain completed slots from later seeds.
            if (len(state["completed"]) > 3*len(codes(code)) + 4
                    or resume_step and resume_step.split(".")[0] not in codes(code)
                    or code != until and state.get("last_verified") == code):
                continue
            summary = validate(out, plan, cfg, code, out)
            state.update(summary=summary, last_verified=code, status="stage_complete")
            write_json(marker, state)
            archive(out, code)
            print(code, summary, flush=True)
    if until == "S2026":
        statistics(out/"per_item", cfg, out/"stats")
        state.update(status="complete")
        write_json(marker, state)
        archive(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--allow_test", action="store_true")
    ap.add_argument("--inputs", type=Path, default=Path("/kaggle/input"))
    ap.add_argument("--output", type=Path, default=Path("/kaggle/working/tv3_week3_test"))
    ap.add_argument("--until", choices=STAGES, default="S2026")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--behavior", choices=list(MODELS), help=argparse.SUPPRESS)
    ap.add_argument("--checkpoint", type=Path, help=argparse.SUPPRESS)
    args = ap.parse_args()
    policy, cfg = settings(args.allow_test)
    if load_config(CONFIG) != cfg:
        raise ValueError("The supplied test configuration differs from the authorized configuration")
    plan = read(ROOT / PLAN_NAME)
    if args.behavior:
        if (args.behavior == "F") != (args.checkpoint is None):
            raise ValueError("Use the pinned FP16 reference or the exact AWQ checkpoint")
        score_behavior(plan, cfg, args.behavior, args.checkpoint, args.output/"behavioral"/f"{args.behavior}.json")
        return
    print("Preflight", preflight(plan, cfg, ROOT / "week3_inputs/tokenizer.json"), flush=True)
    if not args.check_only:
        run(plan, policy, cfg, args.inputs.resolve(), args.output.resolve(), args.until)


if __name__ == "__main__":
    main()
