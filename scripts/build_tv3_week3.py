"""Audit production evidence on CPU and build the private, dev-only TV3 benchmark input."""
import argparse
import csv
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.src.data_belebele import check_dataset
from eval.src.prompt import load_config
from eval.src.stats_bootstrap import discover_completed_runs
from eval.src.week2_quality import tv3_handoffs
from quant.week3 import DEMO, METHODS, MODELS, check_plan, source_digest, verify_zip
from scripts.build_tv1_week3 import write_archive
from scripts.tv1_week3 import CURRENT, TV2, compare_ct08, read, verify_inputs, verify_runs
from vi_typo_calib.data import VARIANTS, digest, file_digest, write_json

DEST = ROOT / "dist/vi-typo-calib-tv3-week3.zip"
STAGE = ROOT / "outputs/week3/tv3/input"
DATA = ROOT / "data/tv3/week3"
FILES = (
    "requirements-kaggle.txt", "requirements-tv3-kaggle.txt", "eval/config/eval.yaml",
    "configs/day14_protocol.json", "quant/config/awq_w4a16.json",
    "quant/__init__.py", "quant/week3.py", "quant/checkpoint.py",
    "eval/__init__.py", "eval/src/__init__.py", "eval/src/bench.py", "eval/src/prompt.py",
    "eval/src/scoring.py", "eval/src/run_eval.py", "eval/src/data_belebele.py",
    "vi_typo_calib/__init__.py", "vi_typo_calib/data.py", "vi_typo_calib/review.py",
)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def inventory(handoffs, metas, policy):
    """The report ZIP alone cannot prove that mounted weights still have these hashes."""
    progress = read(CURRENT / "progress_manifest.json")
    pre = read(CURRENT / "preflight.json")
    qc = read(ROOT / "quant/config/awq_w4a16.json")
    audit = ROOT / "eval/results/reload_check"
    hashes = read(audit / "checkpoint_audit.json")
    replay = read(audit / "import.json")
    codes = [letter + str(seed) for seed in policy["seeds"] for letter in "CRS"]
    if (progress["status"] != "complete" or progress["checked_dev_runs"] != 30
            or [r["code"] for r in progress["runs"]] != codes
            or not replay["verification"]["all_ok"]
            or file_digest(audit / "checkpoint_audit.json") != replay["files_sha256"]["checkpoint_audit.json"]
            or len(hashes) != 9 or sum(map(len, hashes.values())) != 81):
        raise ValueError("Incomplete Week 2 production or independent reload evidence")
    checkpoints, costs = {}, []
    for r in progress["runs"]:
        code = r["code"]
        method, seed = METHODS[code[0]], int(code[1:])
        path, m = handoffs[method, seed]
        reload = m["reload_verification"]
        runs = [metas[method, seed, k] for k in VARIANTS]
        if (m["model_id"] != policy["model_id"] or m["model_revision"] != policy["revision"]
                or m["resolved_commit"] != policy["revision"] or m["quantization"] != qc["quantization"]
                or m["audit"] != pre["manifests"][code] or m["selected_useful_tokens"] != 65536
                or path.relative_to(CURRENT).as_posix() != r["checkpoint"]
                or not m["checkpoint_dir"].endswith("/" + r["checkpoint"])
                or hashes[m["run_id"]] != m["checkpoint_files_sha256"]
                or reload["parameter_dtypes"] != ["bfloat16"]
                or not all(reload[k] for k in ("finite_logits", "compressed_w4a16_verified", "reload_verified"))
                or any(d["checkpoint_path"] != m["checkpoint_dir"] or d["gpu"] != m["gpu"]
                       or d["resumed_rows"] or d["n_truncated"] for d in runs)):
            raise ValueError(f"{code}: review checkpoint, model or dev evidence")
        metrics = dict(sequences=m["selected_sequences"], tokens=m["selected_useful_tokens"],
                       quant_seconds=m["quantization_seconds"], other_seconds=m["non_quantization_seconds"],
                       dev_seconds=round(sum(d["elapsed_seconds"] for d in runs), 3), peak_mib=m["peak_vram_allocated_mb"],
                       reload_peak_mib=reload["reload_peak_vram_allocated_mb"], checkpoint_mib=m["checkpoint_size_mb"])
        if (not all(0 < v < math.inf and math.isclose(v, r[k], abs_tol=1e-6) for k, v in metrics.items())
                or not math.isclose(m["total_seconds"], metrics["quant_seconds"] + metrics["other_seconds"],
                                    abs_tol=.002) or m["gpu"] != r["gpu"]):
            raise ValueError(f"{code}: cost mismatch")
        checkpoints[code] = {k: m[k] for k in ("method", "seed", "run_id", "manifest_sha256",
                                               "checkpoint_files_sha256", "quantization", "audit")}
        costs.append(dict(code=code, gpu=m["gpu"], **metrics, reload_seconds=reload["reload_seconds"],
                          dev_peak_mib=max(d["peak_vram_allocated_mb"] for d in runs),
                          checkpoint=r["checkpoint"], run_id=m["run_id"], manifest_sha256=m["manifest_sha256"],
                          weights_sha256=hashes[m["run_id"]]["model.safetensors"]))
    return checkpoints, costs


def cost_summary(rows, policy, spec):
    score = read(CURRENT / "tv1_score_run.json")
    selection = read(DATA / "selection_summary.json")
    pre = read(CURRENT / "preflight.json")
    ct = read(CURRENT / "ct08_all.json")
    compare_ct08(ct, policy, spec, read(TV2 / "week2_manifest_refs.json")["runs"])
    if (score["run_id"] != selection["score_run_id"] or score["run_id"] != pre["score_run_id"]
            or score["synthetic_run"] or selection["synthetic_run"] or selection["manifest_count"] != len(rows)
            or selection["seeds"] != policy["seeds"] or selection["token_budget"] != 65536
            or not 0 < selection["selection_seconds"] < math.inf):
        raise ValueError("Unexpected TV1 scoring or selection source")
    dev = sum(spec["active_counts"]["dev"].values())
    n = sum(spec["active_counts"]["test"].values()) * 10
    aux = policy["behavioral"]["inputs"] * len(policy["behavioral"]["models"])
    seconds = sum(r["dev_seconds"] for r in rows)
    per_row = seconds / (dev * len(rows))
    bench = pre["trial_estimate"]["benchmark_minutes_total"] * 60
    return dict(
        scope="week1_week2_logs_only", test_evaluation="locked", week3_benchmark="pending_gpu",
        score_run_id=score["run_id"], scoring_seconds=sum(s["scoring_seconds"] for s in score["sessions"]),
        selection_seconds=selection["selection_seconds"], ct08_dev_seconds=ct["total_seconds"],
        ct08_peak_mib=ct["peak_mib"], awq_seconds=sum(r["quant_seconds"] for r in rows),
        other_seconds=sum(r["other_seconds"] for r in rows), awq_dev_seconds=round(seconds, 3),
        awq_dev_predictions=dev*9, reused_fp16_dev_predictions=dev, checkpoints=len(rows),
        total_tokens=sum(r["tokens"] for r in rows), checkpoint_gib=sum(r["checkpoint_mib"] for r in rows)/1024,
        forecast=dict(test_predictions=n, behavioral_predictions=aux, seconds_per_awq_dev_row=per_row,
                      test_hours=per_row*n/3600, behavioral_hours=per_row*aux/3600, benchmark_hours=bench/3600,
                      hours_with_25pct=((n+aux)*per_row + bench)*1.25/3600,
                      excludes=["installation", "model_loads", "independent_replay", "retries"]))


def prepare(stage):
    cfg = load_config()
    policy = read(ROOT / "configs/day14_protocol.json")
    parquet = ROOT / cfg["data"]["parquet"]
    spec = verify_inputs(policy, cfg, parquet)
    check_dataset(parquet, TV2)
    tables, metas, items = discover_completed_runs(CURRENT / "per_item", parquet, cfg, split="dev")
    refs = tv3_handoffs(CURRENT, policy["seeds"])
    keys, _ = verify_runs(metas, policy["seeds"], spec["fp16_reference_seed"], refs, policy["model_id"])
    if (set(tables) != keys or len(keys) != 30 or spec["benchmark"] != cfg["benchmark"]
            or {k: len(v) for k, v in items.items()} != spec["active_counts"]["dev"]):
        raise ValueError("Unexpected dev matrix or benchmark settings")
    checkpoints, rows = inventory(refs, metas, policy)
    # Same ordering as eval.src.bench, after exclusions. Never reuse the pre-freeze FP16 measurement.
    prompts = items["clean"][:cfg["benchmark"]["num_prompts"]]
    ids = [p["item_id"] for p in prompts]
    lengths = tables["fp16", 0, "clean"].loc[ids, "n_prompt_tokens"].tolist()
    if any(df.loc[ids, "n_prompt_tokens"].tolist() != lengths
           for (_, _, kind), df in tables.items() if kind == "clean"):
        raise ValueError("Dev prompt token counts differ between models")
    ref = metas["clean_random", 17, "clean"]
    tokenizer = {k: ref[k] for k in ("tokenizer_vocab_sha256", "chat_template_sha256")}
    if any(any(m[k] != v for k, v in tokenizer.items()) for m in metas.values() if m["config_id"] != "fp16"):
        raise ValueError("AWQ tokenizers differ")
    plan = dict(scope="dev", test_evaluation="locked", model=cfg["model"], benchmark=spec["benchmark"],
                source_sha256=source_digest(), scoring=cfg["scoring"],
                prompt_hash=policy["prompt_hash"], parquet_sha256=spec["parquet_sha256"],
                release_sha256=policy["tv2_version_sha256"], tokenizer=tokenizer, checkpoints=checkpoints,
                prompts=prompts, item_ids_sha256=digest(ids), prompt_lengths=lengths)
    check_plan(plan, cfg, policy)
    demo = []
    for k in VARIANTS:
        q = next(i for i in items[k] if i["item_id"] == DEMO)
        demo.append(dict(item_id=DEMO, condition=k, question=q["question"], answer=q["answer"],
                         **{code: tables[method, seed, k].loc[DEMO, "pred"]
                            for code, (method, seed) in MODELS.items()}, source=q["link"]))
    write_csv(stage / "checkpoints.csv", rows)
    write_csv(stage / "demo_dev.csv", demo)
    write_json(stage / "costs.json", cost_summary(rows, policy, spec))
    write_json(stage / "tv3_week3_input.json", plan)
    return plan


def build(dest=DEST, stage=STAGE):
    if dest.suffix.lower() != ".zip":
        raise ValueError("Expected .zip output")
    prepare(stage)
    files = {name: ROOT / name for name in FILES}
    for name in ("tv3_week3_input.json", "costs.json", "demo_dev.csv", "checkpoints.csv"):
        files[name] = stage / name
    write_archive(dest, files, kaggle_input=True)
    print(f"Verified 9 logs, 81 recorded file hashes and 30 dev runs. Test locked.\n{dest}\n{file_digest(dest)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--output", type=Path, default=DEST)
    group.add_argument("--verify-zip", type=Path, help="Validate GPU results and export the four TV4 JSON files")
    args = ap.parse_args()
    if args.verify_zip:
        dest = STAGE.parent / "verified" / file_digest(args.verify_zip)[:16]
        print(verify_zip(prepare(STAGE), args.verify_zip, dest))
        print(f"Verified GPU evidence in {dest}")
    else:
        build(args.output)
