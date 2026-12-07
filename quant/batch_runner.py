"""Week 2 multi-run GPU orchestrator with persistent progress and budget estimation."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from vi_typo_calib.data import write_json

from .awq_runner import quantize_manifest
from .manifest_adapter import load_quant_config


def discover_manifests(
    manifests_dir: str | Path,
    methods: list[str],
    seeds: list[int],
) -> list[dict[str, Any]]:
    """Locate the expected <method>.seed-<seed>.json files in deterministic run order."""
    root = Path(manifests_dir)
    jobs: list[dict[str, Any]] = []
    # Run seed 17 first across all methods, then 42 and 2026 (matches Day 8-10 / 11-13 schedule).
    for seed in seeds:
        for method in methods:
            path = root / f"{method}.seed-{seed}.json"
            if not path.is_file():
                raise FileNotFoundError(f"Missing expected calibration manifest: {path}")
            jobs.append({"run_name": f"{method}.seed-{seed}", "method": method, "seed": seed, "manifest": str(path)})
    return jobs


def estimate_gpu_budget(
    *,
    trial_quant_seconds: float,
    trial_sequences: int,
    target_tokens: int = 65536,
    avg_tokens_per_seq: float = 350.0,
    n_quant_runs: int = 9,
    eval_minutes_total: float = 45.0,
    reserve_fraction: float = 0.25,
) -> dict[str, Any]:
    """Estimate total GPU hours from Week 1 trial timings + 25% reserve."""
    if trial_quant_seconds <= 0 or trial_sequences <= 0 or avg_tokens_per_seq <= 0:
        raise ValueError("Trial timings and counts must be positive")
    est_sequences_per_run = target_tokens / avg_tokens_per_seq
    sec_per_seq = trial_quant_seconds / trial_sequences
    est_quant_sec_per_run = sec_per_seq * est_sequences_per_run
    # Add ~60s overhead per run for model load, checkpoint save, and reload verification.
    est_quant_total_hours = (n_quant_runs * (est_quant_sec_per_run + 60.0)) / 3600.0
    eval_hours = eval_minutes_total / 60.0
    subtotal_hours = est_quant_total_hours + eval_hours
    total_with_reserve_hours = subtotal_hours * (1.0 + reserve_fraction)
    return {
        "trial_quant_seconds": round(trial_quant_seconds, 2),
        "trial_sequences": trial_sequences,
        "seconds_per_sequence": round(sec_per_seq, 3),
        "estimated_sequences_per_65k_run": round(est_sequences_per_run, 1),
        "estimated_minutes_per_quant_run": round((est_quant_sec_per_run + 60.0) / 60.0, 2),
        "estimated_quant_total_hours_9_runs": round(est_quant_total_hours, 3),
        "estimated_eval_hours": round(eval_hours, 3),
        "reserve_fraction": reserve_fraction,
        "recommended_gpu_hours_with_reserve": round(total_with_reserve_hours, 3),
        "note": "Initial scaling estimate from Week 1 trial; update after seed 17 completes",
    }


def run_batch(
    manifests_dir: str | Path,
    output_root: str | Path,
    *,
    config_path: str | Path | None = None,
    seeds: list[int] | None = None,
    methods: list[str] | None = None,
    device: str = "cuda:0",
    cache_dir: str | None = None,
    local_files_only: bool = False,
    offload_cpu: bool = False,
    resume: bool = False,
    dry_run: bool = False,
    allow_synthetic: bool = False,
) -> dict[str, Any]:
    """Execute or resume all planned quantization runs, saving progress after every run."""
    cfg = load_quant_config(config_path)
    run_seeds = seeds if seeds is not None else list(cfg["seeds"])
    run_methods = methods if methods is not None else list(cfg["methods"])
    jobs = discover_manifests(manifests_dir, run_methods, run_seeds)

    out_dir = Path(output_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    progress_path = out_dir / "progress_manifest.json"

    existing: dict[str, dict[str, Any]] = {}
    if progress_path.exists():
        if not resume:
            raise FileExistsError(f"{progress_path} exists; pass --resume to continue unfinished runs")
        loaded = json.loads(progress_path.read_text(encoding="utf-8"))
        existing = {r["run_name"]: r for r in loaded.get("runs", [])}

    runs_state: dict[str, dict[str, Any]] = {}
    for job in jobs:
        prev = existing.get(job["run_name"])
        if prev and prev.get("status") in ("complete", "dry_run") and Path(prev.get("meta_path", "")).is_file():
            runs_state[job["run_name"]] = prev
        else:
            runs_state[job["run_name"]] = {**job, "status": "pending"}

    def flush_progress(status: str) -> None:
        write_json(progress_path, {
            "protocol_version": cfg["protocol_version"],
            "status": status,
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "total_runs": len(jobs),
            "completed_runs": sum(1 for r in runs_state.values() if r["status"] in ("complete", "dry_run")),
            "runs": [runs_state[j["run_name"]] for j in jobs],
        })

    flush_progress("running")
    for job in jobs:
        name = job["run_name"]
        if runs_state[name]["status"] in ("complete", "dry_run"):
            continue
        runs_state[name]["status"] = "running"
        flush_progress("running")
        run_out = out_dir / name
        try:
            meta = quantize_manifest(
                job["manifest"],
                run_out,
                config_path=config_path,
                device=device,
                cache_dir=cache_dir,
                local_files_only=local_files_only,
                allow_synthetic=allow_synthetic,
                offload_cpu=offload_cpu,
                dry_run=dry_run,
            )
            runs_state[name].update(
                status=meta["status"],
                meta_path=str(run_out / "run_meta.json"),
                checkpoint_dir=meta["checkpoint_dir"],
                quantization_seconds=meta.get("quantization_seconds"),
                peak_vram_allocated_mb=meta.get("peak_vram_allocated_mb"),
                manifest_sha256=meta["manifest_sha256"],
            )
            flush_progress("running")
        except Exception as exc:
            runs_state[name].update(status="failed", error=str(exc))
            flush_progress("interrupted")
            raise

    final_status = "dry_run" if dry_run else "complete"
    flush_progress(final_status)
    return json.loads(progress_path.read_text(encoding="utf-8"))
