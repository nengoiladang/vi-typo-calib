"""Week 2: validate the TV1/TV2 handoff, run AWQ in isolation, require paired dev QA."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from statistics import fmean
from zipfile import ZipFile, ZIP_DEFLATED

from eval.src.data_belebele import check_dataset
from eval.src.prompt import compute_prompt_hash, load_config
from eval.src.qa_checks import run as check_predictions
from quant.awq_runner import library_versions
from quant.batch_runner import discover_manifests, validate_jobs
from quant.checkpoint import validate_handoff
from quant.manifest_adapter import load_and_validate_manifest, load_quant_config, summarize_records
from scripts.tv1_compare_dev import compare_dev
from vi_typo_calib.data import VARIANTS, digest, file_digest, write_json

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/tv2"
PARQUET = ROOT / "eval/data/belebele_vie.parquet"
METHODS = {"clean_random": "C", "mixed_random": "R", "mixed_sensitive": "S"}
ORDER = [f"{letter}{seed}" for seed in (17, 42, 2026) for letter in METHODS.values()]


def read(path):
    return Path(path).read_text(encoding="utf-8-sig")


def read_json(path):
    return json.loads(read(path))


def preflight(inputs):
    """Only accept full, token-exact manifests and the frozen dev release."""
    cfg, ev = load_quant_config(), load_config()
    protocol = read_json(ROOT / "configs/tv1_week2.json")
    plan = protocol["calibration"]
    handoff = read_json(inputs / "handoff.json")
    audit = read_json(DATA / "week2/audit.json")
    version = read_json(DATA / "version.json")
    summary = check_dataset(PARQUET, DATA)
    if (version["status"] != "frozen" or version["test_evaluation"] != "locked"
            or ev["evaluation"]["allow_test_eval"] or ev["evaluation"]["active_split"] != "dev"
            or audit["status"] != "frozen" or audit["review"]["unresolved_pairs"] != 0
            or audit["version_sha256"] != file_digest(DATA / "version.json")
            or audit["active_sha256"] != file_digest(DATA / "active_manifest.jsonl")
            or audit["parquet_sha256"] != summary["parquet_sha256"]
            or version["active_counts"] != audit["active_counts"]):
        raise ValueError("Frozen TV2 release, locked test and dev-only configuration required")
    for name in ("dev_tir.csv", "behavioral_inputs.jsonl"):
        if file_digest(DATA / "week2" / name) != audit["sha256"][name]:
            raise ValueError(f"TV2 handoff changed: {name}")
    if (digest(cfg) != plan["awq_config_digest"] or handoff["protocol_digest"] != digest(protocol)
            or handoff["score_run_id"] != plan["score_run_id"]
            or handoff["scores_sha256"] != plan["scores_sha256"]
            or ev["model"]["revision"] != cfg["model_revision"] or ev["model"]["model_id"] != cfg["model_id"]):
        raise ValueError("Wrong model, quantization config or TV1 protocol")
    jobs = discover_manifests(inputs / "selections", cfg["methods"], cfg["seeds"])
    identities = validate_jobs(jobs, cfg, False)
    expected = {f"{m['method']}.seed-{m['seed']}": m for m in handoff["manifests"]}
    if len(handoff["manifests"]) != 9 or set(expected) != set(audit["verified_manifests"]) or len(expected) != 9:
        raise ValueError("Need all nine manifests verified by TV1 and TV2")
    for job in jobs:
        name = job["run_name"]
        m, rec = load_and_validate_manifest(job["manifest"], cfg)
        info = summarize_records(m, rec)
        if (info != audit["verified_manifests"][name]["audit"]
                or any(expected[name][k] != v for k, v in info.items())
                or file_digest(job["manifest"]) != expected[name]["file_sha256"]
                or info["selected_useful_tokens"] != 65536 or info["trial_run"] or info["synthetic_run"]
                or m["scores_sha256"] != plan["scores_sha256"] or m["score_run_id"] != plan["score_run_id"]):
            raise ValueError(f"TV1/TV2 input mismatch: {name}")
        job.update(code=METHODS[job["method"]] + str(job["seed"]), audit=info,
                   identity=identities[name])
    if [j["code"] for j in jobs] != ORDER:
        raise ValueError("Invalid seed order")
    validate_dev(inputs / "fp16", "fp16", 0, None)
    return jobs, {
        "status": "inputs_verified", "test_evaluation": "locked",
        "data_sha256": summary["parquet_sha256"], "version_sha256": audit["version_sha256"],
        "prompt_hash": compute_prompt_hash(ev), "protocol_digest": digest(protocol),
        "score_run_id": plan["score_run_id"], "dev": version["active_counts"]["dev"],
        "test_counts_only": version["active_counts"]["test"],
        "manifests": {j["code"]: j["audit"] for j in jobs},
        "trial_estimate": read_json(inputs / "gpu_estimate.json"),
    }


def validate_dev(folder, method, seed, run_id):
    names = {f"{method}__seed-{seed}__{k}__dev.meta.json" for k in VARIANTS}
    if names != {p.name for p in folder.glob("*.meta.json")}:
        raise ValueError(f"Incomplete or unexpected dev files for {method} {seed}")
    for name in names:
        m = read_json(folder / name)
        if (m.get("synthetic_run") is not False or m.get("trial_run") is not False
                or m.get("quant_run_id") != run_id or m["tv2_data_status"] != "frozen"
                or m["split"] != "dev" or m["status"] != "complete"
                or name != f"{m['config_id']}__seed-{m['seed']}__{m['condition']}__dev.meta.json"):
            raise ValueError(f"Wrong production identity: {name}")
    qa = check_predictions(folder, PARQUET, load_config(), "dev")
    if not qa["ok"] or qa["n_runs"] != 3:
        raise ValueError(f"Dev QA failed: {[c for c in qa['checks'] if not c['ok']][:3]}")
    return qa


def verify_run(folder, job):
    m = read_json(folder / "run_meta.json")
    reload = m.get("reload_verification") or {}
    if (m.get("status") != "complete" or m.get("run_id") != digest(job["identity"])
            or any(m.get(k) != v for k, v in job["identity"].items())
            or m["audit"] != job["audit"] or not m["device"].startswith("cuda")
            or not all(reload.get(k) for k in ("reload_verified", "finite_logits", "compressed_w4a16_verified"))):
        raise ValueError(f"Invalid checkpoint, environment or manifest: {folder}")
    validate_handoff(folder / "checkpoint", m["model_id"], m["model_revision"], allow_trial=False)
    return m


def execute(log, args):
    log.parent.mkdir(parents=True, exist_ok=True)
    print("▶", *map(str, args), flush=True)
    with log.open("a", encoding="utf-8") as stream:
        rc = subprocess.call([sys.executable, "-u", *map(str, args)], cwd=ROOT, stdout=stream,
                             stderr=subprocess.STDOUT)
    if rc:
        raise RuntimeError(f"Exit {rc}, see {log}\n{log.read_text(encoding='utf-8', errors='replace')[-2000:]}")


def quantize(out, job):
    base = out / "quant" / job["run_name"]
    # Never overwrite an interrupted attempt. A completed checkpoint must verify before reuse.
    attempt = base
    index = 1
    while attempt.exists():
        meta = attempt / "run_meta.json"
        if meta.exists() and read_json(meta).get("status") == "complete":
            return attempt, verify_run(attempt, job)
        index += 1
        attempt = base / f"attempt-{index}"
    if shutil.disk_usage(out).free < 2 * 1024**3:
        raise OSError("Less than 2 GiB free for the next checkpoint. Save the current output.")
    execute(out / "logs" / f"{job['code']}-awq.log",
            ["-m", "quant", "quantize", "--manifest", job["manifest"], "--output", attempt,
             "--cache-dir", os.environ.get("HF_HUB_CACHE", str(ROOT / ".cache/huggingface"))])
    return attempt, verify_run(attempt, job)


def evaluate(out, folder, job, meta):
    dev = out / "dev" / job["run_name"]
    for k in VARIANTS:
        name = f"{job['method']}__seed-{job['seed']}__{k}__dev"
        target = dev / (name + ".meta.json")
        if target.exists() and read_json(target).get("status") == "complete":
            continue  # all three results, hashes and IDs are checked together below
        execute(out / "logs" / (name + ".log"),
                ["eval/src/run_eval.py", "--config_id", job["method"], "--seed", job["seed"],
                 "--condition", k, "--split", "dev", "--checkpoint", folder / "checkpoint",
                 "--output_dir", dev, "--device", "cuda:0", "--resume"])
    qa = validate_dev(dev, job["method"], job["seed"], meta["run_id"])
    write_json(dev / "qa.json", qa)
    return dev, qa


def forecast(report, finished):
    """Wall-time for upcoming work only. Reference dev predictions already exist."""
    trial = report["trial_estimate"]
    pending = list(report["manifests"].values())[len(finished):]
    dev_rows = sum(report["dev"].values())
    # Trial estimate includes one dev and four dev-equivalents of test for ten models.
    sec_per_row = trial["estimated_eval_hours"] * 3600 / (5 * 10 * dev_rows)
    if finished:
        sec_per_row = fmean(r["dev_seconds"] for r in finished) / dev_rows
    scale = (sum(r["quant_seconds"] for r in finished) / sum(r["sequences"] for r in finished)
             if finished else trial["seconds_per_sequence"])
    overhead = (fmean(r["other_seconds"] for r in finished) if finished else trial["overhead_seconds_per_run"])
    quant = sum(scale * r["selected_sequences"] + overhead for r in pending)
    test = sum(report["test_counts_only"].values()) * 10
    dev = len(pending) * dev_rows * sec_per_row
    week3 = test * sec_per_row + trial["benchmark_minutes_total"] * 60
    return dict(based_on=len(finished), pending_checkpoints=len(pending), pending_dev_rows=len(pending)*dev_rows,
                test_predictions=test, awq_hours=round(quant/3600, 3), dev_hours=round(dev/3600, 3),
                week3_test_and_benchmark_hours=round(week3/3600, 3),
                remaining_gpu_hours_with_25pct=round((quant + dev + week3)*1.25/3600, 2),
                excludes="CT08, optional behavioral set, setup, evaluation reloads and independent replay")


def export_reports(out):
    """Lightweight handoff. Weights stay in quant/, avoiding a second 14 GiB copy."""
    dest = out / "tv3_week2_reports.zip"
    with ZipFile(dest.with_suffix(".tmp"), "w", compression=ZIP_DEFLATED) as z:
        for p in sorted(out.rglob("*")):
            rel = p.relative_to(out)
            if p.is_file() and "checkpoint" not in rel.parts and p.suffix in {".json", ".csv", ".jsonl", ".txt"}:
                z.write(p, rel.as_posix())
    dest.with_suffix(".tmp").replace(dest)


def collect(results, jobs, out):
    # Build a flat, TV1/TV4-compatible directory only from validated runs.
    per_item = out / "per_item"
    per_item.mkdir(exist_ok=True)
    expected = set()
    for directory in results:
        for f in directory.glob("*__dev.*"):
            if f.name.endswith((".jsonl", ".csv", ".meta.json")):
                if f.name in expected:
                    raise ValueError(f"Duplicate prediction file: {f.name}")
                expected.add(f.name)
                shutil.copyfile(f, per_item / f.name)
    if {f.name for f in per_item.iterdir()} != expected:
        raise ValueError("Unexpected old predictions in per_item. Resume to at least the last completed stage.")
    qa = check_predictions(per_item, PARQUET, load_config(), "dev")
    if not qa["ok"] or qa["synthetic_run"] or qa["n_runs"] != 3 * (1 + len(jobs)):
        raise ValueError("Combined TV4 dev checks failed")
    write_json(out / "qa_dev.json", qa)
    if len(jobs) == len(ORDER):
        write_json(out / "rs_dev.json", compare_dev(per_item))
    return qa["n_runs"]


def run(inputs, out, until, *, check_only=False):
    jobs, report = preflight(inputs)
    out.mkdir(parents=True, exist_ok=True)
    report["estimate"] = forecast(report, [])
    if check_only:
        write_json(out / "preflight.json", report)
        print("9/9 manifests, FP16 dev and frozen release verified. Test locked.", report["estimate"])
        return report
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Enable GPU on Kaggle or use --check-only")
    gpu = torch.cuda.get_device_name(0)
    identity = dict(data=report["data_sha256"], protocol=report["protocol_digest"],
                    prompt=report["prompt_hash"], gpu=gpu, libraries=library_versions(),
                    code={p.name: file_digest(p) for p in (
                        Path(__file__), ROOT / "eval/src/run_eval.py", ROOT / "eval/src/scoring.py",
                        ROOT / "eval/src/prompt.py", ROOT / "eval/config/eval.yaml")})
    marker = out / "environment.json"
    if marker.exists() and read_json(marker) != identity:
        raise ValueError("GPU, code, libraries or data changed. Preserve results and use the original environment.")
    write_json(marker, identity)
    write_json(out / "preflight.json", report)
    target = ORDER.index(until)+1
    progress = out / "progress_manifest.json"
    if progress.exists() and len(read_json(progress)["runs"]) > target:
        raise ValueError("Choose an UNTIL at or after the saved progress")
    finished, dirs = [], [inputs / "fp16"]
    state = dict(status="running", runs=finished, test_evaluation="locked", target=until)
    try:
        for job in jobs[:target]:
            if job["seed"] != 17 and [r["code"] for r in finished[:3]] != ORDER[:3]:
                raise RuntimeError("Missing C17/R17/S17 checks")
            state.update(current=job["code"], status="running")
            write_json(progress, state)
            folder, m = quantize(out, job)
            if m["gpu"] != gpu:
                raise ValueError("GPU differs from the current session")
            dev, qa = evaluate(out, folder, job, m)
            dirs.append(dev)
            seconds = sum(read_json(p)["elapsed_seconds"] for p in dev.glob("*.meta.json"))
            row = dict(code=job["code"], run_id=m["run_id"], checkpoint=(folder / "checkpoint").relative_to(out).as_posix(),
                       manifest_sha256=m["manifest_sha256"], sequences=m["selected_sequences"],
                       tokens=m["selected_useful_tokens"], gpu=m["gpu"], quant_seconds=m["quantization_seconds"],
                       other_seconds=m["non_quantization_seconds"], dev_seconds=seconds,
                       peak_mib=m["peak_vram_allocated_mb"], reload_peak_mib=m["reload_verification"]["reload_peak_vram_allocated_mb"],
                       checkpoint_mib=m["checkpoint_size_mb"], reload_dtypes=m["reload_verification"]["parameter_dtypes"],
                       dev_accuracy={r["condition"]: r["accuracy"] for r in qa["runs"]})
            finished.append(row)
            state["estimate"] = forecast(report, finished)
            # Run joint QA before the next seed and at a user-selected partial stop.
            if len(finished) % 3 == 0 or len(finished) == target:
                # A resumed run can already contain later seed files. Check the prefix in isolation.
                if len(finished) < target:
                    gate = out / "gates" / job["code"]
                    gate.mkdir(parents=True, exist_ok=True)
                else:
                    gate = out
                state["checked_dev_runs"] = collect(dirs, finished, gate)
            write_json(progress, state)
            print(job["code"], "verified", row["dev_accuracy"], state["estimate"], flush=True)
        state.update(status="complete" if len(finished) == 9 else "stage_complete", current=None)
    except BaseException as e:
        state.update(status="interrupted", error=str(e))
        raise
    finally:
        write_json(progress, state)
        export_reports(out)
    return state


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT / "week2_inputs")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--until", choices=ORDER, default="S17")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    run(args.inputs.resolve(), args.output.resolve(), args.until, check_only=args.check_only)
