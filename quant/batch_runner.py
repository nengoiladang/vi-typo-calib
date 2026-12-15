"""Week 2 multi-run GPU orchestrator with persistent progress and budget estimation."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from vi_typo_calib.data import digest, write_json

from .awq_runner import quantize_manifest, run_identity_for
from .checkpoint import validate_handoff
from .manifest_adapter import load_and_validate_manifest, load_quant_config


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
    scoring_minutes_total: float | None = None,
    benchmark_minutes_total: float | None = None,
    overhead_seconds_per_run: float = 60.0,
) -> dict[str, Any]:
    """Estimate total GPU hours from Week 1 trial timings + 25% reserve."""
    if trial_quant_seconds <= 0 or trial_sequences <= 0 or avg_tokens_per_seq <= 0:
        raise ValueError("Trial timings and counts must be positive")
    if min(target_tokens, n_quant_runs) <= 0 or min(eval_minutes_total, reserve_fraction, overhead_seconds_per_run) < 0:
        raise ValueError("Invalid GPU estimate budget parameters")
    if any(v is not None and v < 0 for v in (scoring_minutes_total, benchmark_minutes_total)):
        raise ValueError("Stage timings must be non-negative")
    est_sequences_per_run = target_tokens / avg_tokens_per_seq
    sec_per_seq = trial_quant_seconds / trial_sequences
    est_quant_sec_per_run = sec_per_seq * est_sequences_per_run
    # Add ~60s overhead per run for model load, checkpoint save, and reload verification.
    est_quant_total_hours = (n_quant_runs * (est_quant_sec_per_run + overhead_seconds_per_run)) / 3600.0
    eval_hours = eval_minutes_total / 60.0
    subtotal_hours = est_quant_total_hours + eval_hours + ((scoring_minutes_total or 0) + (benchmark_minutes_total or 0)) / 60
    total_with_reserve_hours = subtotal_hours * (1.0 + reserve_fraction)
    return {
        "trial_quant_seconds": round(trial_quant_seconds, 2),
        "trial_sequences": trial_sequences,
        "seconds_per_sequence": round(sec_per_seq, 3),
        "estimated_sequences_per_65k_run": round(est_sequences_per_run, 1),
        "estimated_minutes_per_quant_run": round((est_quant_sec_per_run + overhead_seconds_per_run) / 60.0, 2),
        "estimated_quant_total_hours_9_runs": round(est_quant_total_hours, 3),
        "estimated_eval_hours": round(eval_hours, 3),
        "reserve_fraction": reserve_fraction,
        "scoring_minutes_total": scoring_minutes_total,
        "benchmark_minutes_total": benchmark_minutes_total,
        "overhead_seconds_per_run": overhead_seconds_per_run,
        "n_quant_runs": n_quant_runs,
        "estimate_complete": scoring_minutes_total is not None and benchmark_minutes_total is not None,
        "recommended_gpu_hours_with_reserve": round(total_with_reserve_hours, 3),
        "note": "Planning estimate, not a quota guarantee. Scoring and benchmark timings are required for a complete estimate; update after seed 17.",
    }


def validate_jobs(jobs, cfg, allow_synthetic):
    manifests, identities = {}, {}
    for job in jobs:
        m, records = load_and_validate_manifest(job["manifest"], cfg, allow_synthetic=allow_synthetic)
        if m["method"] != job["method"] or m["seed"] != job["seed"]:
            raise ValueError("Manifest method/seed does not match its filename")
        manifests[(m["seed"], m["method"])] = m
        identities[job["run_name"]] = run_identity_for(cfg, m, records)
    for seed in {j["seed"] for j in jobs}:
        a, b = (manifests.get((seed, name)) for name in ("mixed_random", "mixed_sensitive"))
        if a is None or b is None:
            continue
        for key in ("score_run_id", "scores_sha256", "model", "synthetic_run", "stratum_quarter_quotas"):
            if a.get(key) != b.get(key):
                raise ValueError(f"Mixtures must share {key}")
        clean = lambda m: [(e["id"], e["token_ids"]) for e in m["entries"] if e["variant"] == "clean"]
        if clean(a) != clean(b):
            raise ValueError("Mixtures must share the exact clean portion")
        def quotas(m):
            result = {}
            for e in m["entries"]:
                # TV2 records one source URL per article. TV1 allocates by stratum,
                # so the two noisy samples may use different articles in the same group.
                k = (e["variant"], e["stratum"])
                result[k] = result.get(k, 0) + e["useful_tokens"]
            if "stratum_quarter_quotas" in m:
                expected = {(variant, group): weight * quarter
                            for group, quarter in m["stratum_quarter_quotas"].items() if quarter
                            for variant, weight in (("clean", 2), ("strip_diacritics", 1), ("swap_adjacent", 1))}
                if result != expected:
                    raise ValueError("Mixture token totals differ from declared stratum quotas")
            return result
        if quotas(a) != quotas(b):
            raise ValueError("Mixtures must share token quotas by variant and stratum")
    return identities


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
    if offload_cpu:
        cfg["quantization"]["offload_to_cpu"] = True
    run_seeds = seeds if seeds is not None else list(cfg["seeds"])
    run_methods = methods if methods is not None else list(cfg["methods"])
    jobs = discover_manifests(manifests_dir, run_methods, run_seeds)
    identities = validate_jobs(jobs, cfg, allow_synthetic)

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
        reusable = False
        if prev and prev.get("status") in ("complete", "dry_run"):
            path = Path(prev.get("meta_path", ""))
            if not path.is_file():
                raise ValueError(f"Cannot resume {job['run_name']}: run metadata missing")
            meta = json.loads(path.read_text(encoding="utf-8"))
            if meta.get("run_id") != digest(identities[job["run_name"]]):
                raise ValueError("Cannot resume: manifest/config/runner identity changed; use a new output root")
            reusable = meta.get("status") == ("dry_run" if dry_run else "complete")
            if reusable and not dry_run:
                validate_handoff(meta["checkpoint_dir"], cfg["model_id"], cfg["model_revision"], allow_trial=False)
        runs_state[job["run_name"]] = prev if reusable else {**job, "status": "pending"}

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
        # Preserve incomplete attempts and dry-run evidence when starting a real run.
        attempt = 1
        while (run_out / "run_meta.json").exists() or (run_out / "checkpoint").exists():
            attempt += 1
            run_out = out_dir / name / f"attempt-{attempt}"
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
