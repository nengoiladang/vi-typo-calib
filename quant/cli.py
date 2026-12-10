"""Command-line entry points for TV3 AWQ quantization, batching, and benchmarking."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from vi_typo_calib.data import write_json

from .awq_runner import quantize_manifest, verify_reload_and_infer
from .batch_runner import estimate_gpu_budget, run_batch
from .bench import benchmark_checkpoint
from .manifest_adapter import load_and_validate_manifest, load_quant_config, summarize_records
from .trial_manifest import build_trial_manifest, trial_from_selection


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description="TV3: AWQ W4A16 quantization and GPU orchestration")
    sub = root.add_subparsers(dest="command", required=True)

    val = sub.add_parser("validate-manifest", help="Verify manifest SHA-256 and exact token_ids without GPU")
    val.add_argument("--manifest", required=True)
    val.add_argument("--config", default=None)
    val.add_argument("--allow-synthetic", action="store_true")
    val.add_argument("--allow-trial", action="store_true")
    val.add_argument("--limit", type=int)

    trial = sub.add_parser("make-trial-manifest", help="Build an 8-16 sequence Week 1 trial manifest")
    trial.add_argument("--input", help="Optional JSONL (e.g. data/tv2/pilot20.jsonl)")
    trial.add_argument("--selection", help="TV1 selection manifest for the Day-7 token-exact integration trial")
    trial.add_argument("--output", required=True)
    trial.add_argument("--limit", type=int, default=16)
    trial.add_argument("--config", default=None)
    trial.add_argument("--cache-dir", default=None)
    trial.add_argument("--local-files-only", action="store_true")

    q = sub.add_parser("quantize", help="Quantize Qwen2.5-1.5B-Instruct with AWQ W4A16 from a TV1 manifest")
    q.add_argument("--manifest", required=True)
    q.add_argument("--output", required=True)
    q.add_argument("--config", default=None)
    q.add_argument("--device", default="cuda:0")
    q.add_argument("--cache-dir", default=".cache/huggingface")
    q.add_argument("--local-files-only", action="store_true")
    q.add_argument("--allow-synthetic", action="store_true")
    q.add_argument("--allow-trial", action="store_true")
    q.add_argument("--limit", type=int)
    q.add_argument("--offload-cpu", action="store_true")
    q.add_argument("--dry-run", action="store_true")
    q.add_argument("--skip-reload-check", action="store_true")

    rel = sub.add_parser("verify-reload", help="Reload a saved 4-bit checkpoint using TV4's loading path")
    rel.add_argument("--checkpoint", required=True)
    rel.add_argument("--config", default=None)
    rel.add_argument("--device", default="cuda:0")
    rel.add_argument("--cache-dir", default=".cache/huggingface")
    rel.add_argument("--local-files-only", action="store_true")

    batch = sub.add_parser("batch", help="Run or resume all Week 2 quantization runs from a manifest directory")
    batch.add_argument("--manifests-dir", required=True)
    batch.add_argument("--output", required=True)
    batch.add_argument("--config", default=None)
    batch.add_argument("--seeds", type=int, nargs="+")
    batch.add_argument("--methods", nargs="+")
    batch.add_argument("--device", default="cuda:0")
    batch.add_argument("--cache-dir", default=".cache/huggingface")
    batch.add_argument("--local-files-only", action="store_true")
    batch.add_argument("--offload-cpu", action="store_true")
    batch.add_argument("--resume", action="store_true")
    batch.add_argument("--dry-run", action="store_true")
    batch.add_argument("--allow-synthetic", action="store_true")

    est = sub.add_parser("estimate-budget", help="Estimate total Week 2 GPU hours from Week 1 trial run_meta.json")
    est.add_argument("--trial-meta", required=True)
    est.add_argument("--output", default=None)
    est.add_argument("--avg-tokens", type=float, default=350.0)
    est.add_argument("--eval-minutes", type=float, default=45.0)
    est.add_argument("--reserve", type=float, default=0.25)
    est.add_argument("--scoring-minutes", type=float, default=None)
    est.add_argument("--benchmark-minutes", type=float, default=None)
    est.add_argument("--overhead-seconds", type=float, default=60.0)

    bm = sub.add_parser("bench", help="Benchmark VRAM and latency on >=20 fixed Vietnamese prompts")
    bm.add_argument("--checkpoint", default=None, help="4-bit checkpoint dir; omit for FP16 reference")
    bm.add_argument("--output", required=True)
    bm.add_argument("--config", default=None)
    bm.add_argument("--device", default="cuda:0")
    bm.add_argument("--cache-dir", default=".cache/huggingface")
    bm.add_argument("--local-files-only", action="store_true")

    return root


def run(args: argparse.Namespace) -> dict:
    cfg = load_quant_config(getattr(args, "config", None))
    if args.command == "validate-manifest":
        manifest, records = load_and_validate_manifest(
            args.manifest,
            cfg,
            allow_synthetic=args.allow_synthetic,
            allow_trial=args.allow_trial,
            limit_sequences=args.limit,
        )
        return summarize_records(manifest, records)
    if args.command == "make-trial-manifest":
        if args.selection:
            if args.input:
                raise ValueError("--selection and --input are mutually exclusive")
            return trial_from_selection(args.selection, args.output, limit=args.limit, config_path=args.config)
        return build_trial_manifest(
            model_id=cfg["model_id"],
            revision=cfg["model_revision"],
            output_path=args.output,
            input_jsonl=args.input,
            limit=args.limit,
            max_sequence_tokens=cfg["max_sequence_tokens"],
            cache_dir=args.cache_dir,
            local_files_only=args.local_files_only,
        )
    if args.command == "quantize":
        return quantize_manifest(
            args.manifest,
            args.output,
            config_path=args.config,
            device=args.device,
            cache_dir=args.cache_dir,
            local_files_only=args.local_files_only,
            allow_synthetic=args.allow_synthetic,
            allow_trial=args.allow_trial,
            limit_sequences=args.limit,
            offload_cpu=args.offload_cpu,
            dry_run=args.dry_run,
            verify_reload=not args.skip_reload_check,
        )
    if args.command == "verify-reload":
        return verify_reload_and_infer(
            args.checkpoint,
            model_id=cfg["model_id"],
            model_revision=cfg["model_revision"],
            device=args.device,
            cache_dir=args.cache_dir,
            local_files_only=args.local_files_only,
            quant_cfg=cfg["quantization"],
            attn_implementation=cfg["attn_implementation"],
        )
    if args.command == "batch":
        return run_batch(
            args.manifests_dir,
            args.output,
            config_path=args.config,
            seeds=args.seeds,
            methods=args.methods,
            device=args.device,
            cache_dir=args.cache_dir,
            local_files_only=args.local_files_only,
            offload_cpu=args.offload_cpu,
            resume=args.resume,
            dry_run=args.dry_run,
            allow_synthetic=args.allow_synthetic,
        )
    if args.command == "estimate-budget":
        meta = json.loads(Path(args.trial_meta).read_text(encoding="utf-8"))
        report = estimate_gpu_budget(
            trial_quant_seconds=float(meta["quantization_seconds"]),
            trial_sequences=int(meta["selected_sequences"]),
            target_tokens=int(cfg["expected_token_budget"]),
            avg_tokens_per_seq=args.avg_tokens,
            n_quant_runs=len(cfg["methods"]) * len(cfg["seeds"]),
            eval_minutes_total=args.eval_minutes,
            reserve_fraction=args.reserve,
            scoring_minutes_total=args.scoring_minutes,
            benchmark_minutes_total=args.benchmark_minutes,
            overhead_seconds_per_run=args.overhead_seconds,
        )
        if args.output:
            write_json(args.output, report)
        return report
    if args.command == "bench":
        return benchmark_checkpoint(
            args.checkpoint,
            args.output,
            config_path=args.config,
            device=args.device,
            cache_dir=args.cache_dir,
            local_files_only=args.local_files_only,
        )
    raise ValueError(f"Unknown command: {args.command}")


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    try:
        print(json.dumps(run(args), ensure_ascii=False, indent=2, allow_nan=False))
    except (ValueError, OSError, ImportError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
