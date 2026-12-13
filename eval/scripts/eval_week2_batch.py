"""Batch evaluation runner for TV4 Week 2 (Days 8-14) on DEV split.

Consumes TV3's quantization directory (progress_manifest.json or <method>.seed-<seed>/checkpoint),
evaluates FP16 + available 4-bit checkpoints across all 3 conditions with --resume, performs a
partial reload reproducibility check on a saved 4-bit checkpoint, and runs QA + bootstrap + trial plots.
Never touches the TEST split.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.src import plot_results, qa_checks, run_eval, stats_bootstrap, week2_quality  # noqa: E402
from eval.src.data_belebele import CONDITIONS  # noqa: E402
from eval.src.prompt import load_config  # noqa: E402
from vi_typo_calib.data import file_digest  # noqa: E402

QUANT_METHODS = ("clean_random", "mixed_random", "mixed_sensitive")


def discover_tv3_checkpoints(quant_dir: Path, seeds: list[int]) -> list[dict[str, Any]]:
    """Return completed (method, seed, checkpoint_dir) entries in deterministic schedule order."""
    if not quant_dir.exists():
        raise FileNotFoundError(f"TV3 quantization directory not found: {quant_dir}")

    by_name: dict[str, str] = {}
    prog_path = quant_dir / "progress_manifest.json"
    if prog_path.is_file():
        prog = json.loads(prog_path.read_text(encoding="utf-8"))
        for r in prog.get("runs", []):
            if r.get("status") == "complete" and r.get("checkpoint_dir"):
                by_name[str(r["run_name"])] = str(r["checkpoint_dir"])

    found: list[dict[str, Any]] = []
    for seed in seeds:
        for method in QUANT_METHODS:
            name = f"{method}.seed-{seed}"
            ckpt_str = by_name.get(name)
            ckpt = Path(ckpt_str) if ckpt_str else (quant_dir / name / "checkpoint")
            if not ckpt.is_dir() and (quant_dir / name).is_dir():
                attempts = sorted((quant_dir / name).glob("attempt-*/checkpoint"))
                if attempts:
                    ckpt = attempts[-1]
            if ckpt.is_dir():
                found.append({"run_name": name, "method": method, "seed": seed, "checkpoint": str(ckpt)})
    return found


def _fp16_needs_refresh(results_dir: Path, parquet_path: Path, fp_seed: int, smoke: bool) -> bool:
    pq_sha = file_digest(parquet_path)
    for cond in CONDITIONS:
        key = run_eval.run_key("fp16", fp_seed, cond, "dev", smoke=smoke)
        mpath = results_dir / f"{key}.meta.json"
        if not mpath.is_file():
            return True
        meta = json.loads(mpath.read_text(encoding="utf-8"))
        if meta.get("status") != "complete" or meta.get("data_sha256") != pq_sha:
            return True
    return False


def main(argv: list[str] | None = None) -> dict[str, Any]:
    ap = argparse.ArgumentParser(description="Run TV4 Week 2 dev evaluation, reload verification, bootstrap, and trial plots.")
    ap.add_argument("--config", default=str(ROOT / "eval" / "config" / "eval.yaml"))
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--quant-dir", default=None, help="TV3 output directory containing <method>.seed-<seed>/checkpoint")
    ap.add_argument("--stage", default="seed17", choices=["seed17", "full"])
    ap.add_argument("--results-dir", default=None)
    ap.add_argument("--reload-dir", default=str(ROOT / "eval" / "results" / "reload_check"))
    ap.add_argument("--reload-target", default="mixed_sensitive.seed-17",
                    help="<method>.seed-<seed> checkpoint to re-evaluate partially for reload verification")
    ap.add_argument("--reload-limit", type=int, default=50)
    ap.add_argument("--reload-condition", default="clean", choices=CONDITIONS)
    ap.add_argument("--refresh-fp16", action="store_true",
                    help="Archive/overwrite stale FP16 dev runs if their parquet SHA-256 differs from current dataset")
    ap.add_argument("--device", default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--tv1-score-run", default=None)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    parquet_path = Path(args.dataset or ROOT / cfg["data"]["parquet"])
    results_dir = Path(args.results_dir or ROOT / cfg["paths"]["per_item"])
    reload_dir = Path(args.reload_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    target_seeds = [17] if args.stage == "seed17" else [int(s) for s in cfg["evaluation"]["seeds"]]
    fp_seed = int(cfg["evaluation"]["fp16_reference_seed"])

    common_flags = ["--config", str(args.config), "--dataset", str(parquet_path), "--output_dir", str(results_dir)]
    if args.device:
        common_flags += ["--device", args.device]
    if args.batch_size:
        common_flags += ["--batch_size", str(args.batch_size)]
    if args.smoke:
        common_flags.append("--smoke")

    # 1. Ensure FP16 dev reference is present and synced with current parquet
    if _fp16_needs_refresh(results_dir, parquet_path, fp_seed, args.smoke):
        if args.refresh_fp16:
            archive = results_dir / "historical_parquet_mismatch"
            archive.mkdir(parents=True, exist_ok=True)
            for cond in CONDITIONS:
                key = run_eval.run_key("fp16", fp_seed, cond, "dev", smoke=args.smoke)
                for ext in (".jsonl", ".csv", ".meta.json"):
                    src = results_dir / f"{key}{ext}"
                    if src.is_file():
                        src.replace(archive / src.name)
        for cond in CONDITIONS:
            run_eval.main(["--config_id", "fp16", "--condition", cond, "--split", "dev", "--resume", *common_flags])

    # 2. Evaluate available 4-bit checkpoints on DEV
    checkpoints: list[dict[str, Any]] = []
    if args.smoke:
        checkpoints = [
            {"run_name": f"{m}.seed-{s}", "method": m, "seed": s, "checkpoint": None}
            for s in target_seeds
            for m in QUANT_METHODS
        ]
    elif args.quant_dir:
        checkpoints = discover_tv3_checkpoints(Path(args.quant_dir), target_seeds)

    for job in checkpoints:
        for cond in CONDITIONS:
            cli = [
                "--config_id", job["method"],
                "--seed", str(job["seed"]),
                "--condition", cond,
                "--split", "dev",
                "--resume",
                *common_flags,
            ]
            if job["checkpoint"]:
                cli += ["--checkpoint", job["checkpoint"]]
            run_eval.main(cli)

    # 3. Partial reload verification on target 4-bit checkpoint
    reload_job = next((j for j in checkpoints if j["run_name"] == args.reload_target), checkpoints[0] if checkpoints else None)
    if reload_job is not None:
        reload_dir.mkdir(parents=True, exist_ok=True)
        r_flags = [
            "--config_id", reload_job["method"],
            "--seed", str(reload_job["seed"]),
            "--condition", args.reload_condition,
            "--split", "dev",
            "--limit", str(args.reload_limit),
            "--resume",
            "--config", str(args.config),
            "--dataset", str(parquet_path),
            "--output_dir", str(reload_dir),
        ]
        if args.device:
            r_flags += ["--device", args.device]
        if args.batch_size:
            r_flags += ["--batch_size", str(args.batch_size)]
        if args.smoke:
            r_flags.append("--smoke")
        elif reload_job["checkpoint"]:
            r_flags += ["--checkpoint", reload_job["checkpoint"]]
        run_eval.main(r_flags)

    # 4. Run QA, Week 2 quality report, paired cluster bootstrap, and trial figures
    qa_rep = qa_checks.run(results_dir, parquet_path, cfg, "dev", include_smoke=args.smoke)
    q_args = [
        "--config", str(args.config),
        "--dataset", str(parquet_path),
        "--results-dir", str(results_dir),
        "--reload-dir", str(reload_dir),
        "--stage", args.stage,
    ]
    if args.quant_dir:
        q_args += ["--quant-dir", str(args.quant_dir)]
    if args.smoke:
        q_args.append("--include-smoke")
    qual = week2_quality.main(q_args)

    b_args = [
        "--config", str(args.config),
        "--dataset", str(parquet_path),
        "--results-dir", str(results_dir),
        "--split", "dev",
        "--seeds", *[str(s) for s in target_seeds],
    ]
    if args.smoke:
        b_args.append("--include-smoke")
    boot = stats_bootstrap.main(b_args)

    stem = "bootstrap__dev" + ("__smoke" if args.smoke else "")
    p_args = [
        "--bootstrap-json", str(ROOT / "eval" / "results" / "stats" / f"{stem}.json"),
        "--results-dir", str(results_dir),
    ]
    if args.tv1_score_run:
        p_args += ["--tv1-score-run", str(args.tv1_score_run)]
    if args.quant_dir and (Path(args.quant_dir) / "progress_manifest.json").is_file():
        p_args += ["--tv3-progress", str(Path(args.quant_dir) / "progress_manifest.json")]
    figs = plot_results.main(p_args)

    return {
        "qa_ok": qa_rep["ok"],
        "valid_runs": qual["quality"]["valid_runs"],
        "expected_runs": qual["quality"]["expected_runs"],
        "reload_ok": qual["quality"]["reload_verification"]["all_ok"],
        "matrix_complete": boot["matrix_complete"],
        "figures": list(figs["figures"].keys()),
    }


if __name__ == "__main__":
    main()
