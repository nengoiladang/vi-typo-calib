"""Command-line entry points for a local smoke run and Kaggle FP16 scoring."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .data import file_digest, load_config, read_jsonl, validate_candidates, write_json


def parser():
    root = argparse.ArgumentParser(description="TV1 week 1: Vietnamese typo-sensitivity scoring")
    sub = root.add_subparsers(dest="command", required=True)
    validate = sub.add_parser("validate", help="Validate TV2's JSONL contract without loading a model")
    validate.add_argument("--input", required=True)
    validate.add_argument("--exclude-documents", help="JSON array of evaluation document IDs")
    for name in ("score", "smoke"):
        child = sub.add_parser(name, help="Pretrained FP16 scoring" if name == "score" else "Synthetic CPU smoke only")
        child.add_argument("--input", required=True)
        child.add_argument("--config", default="configs/tv1_week1.json")
        child.add_argument("--output", required=True)
        child.add_argument("--resume", action="store_true")
        child.add_argument("--limit", type=int)
        child.add_argument("--exclude-documents")
        if name == "score":
            child.add_argument("--revision", required=True)
            child.add_argument("--device", default="cuda:0")
            child.add_argument("--cache-dir", default=".cache/huggingface")
            child.add_argument("--local-files-only", action="store_true")
    select = sub.add_parser("select", help="Create all three methods for each seed from completed scores")
    select.add_argument("--scores", required=True)
    select.add_argument("--output", required=True)
    select.add_argument("--token-budget", type=int)
    select.add_argument("--seeds", type=int, nargs="+")
    select.add_argument("--top-fraction", type=float)
    return root


def load_candidates(args):
    rows = read_jsonl(args.input)
    excluded = set()
    exclusion_sha = None
    if args.exclude_documents:
        values = json.loads(Path(args.exclude_documents).read_text(encoding="utf-8-sig"))
        if not isinstance(values, list) or any(not isinstance(item, str) for item in values):
            raise ValueError("Excluded documents must be a JSON array of document IDs")
        excluded = set(values)
        exclusion_sha = file_digest(args.exclude_documents)
    validate_candidates(rows, excluded)
    if getattr(args, "limit", None) is not None:
        if args.limit <= 0 or args.limit > len(rows):
            raise ValueError("--limit must be between 1 and the candidate pool size")
        rows = sorted(rows, key=lambda r: r["id"])[:args.limit]
    return rows, exclusion_sha


def run(args):
    if args.command == "select":
        from .selection import select_to_directory
        return select_to_directory(args.scores, args.output, token_budget=args.token_budget,
                                   seeds=args.seeds, top_fraction=args.top_fraction)
    rows, exclusion_sha = load_candidates(args)
    if args.command == "validate":
        return {"valid_candidates": len(rows), "input_sha256": file_digest(args.input),
                "synthetic_candidates": sum(row["synthetic"] for row in rows),
                "note": "Schema/exact duplicates only; semantic review and near-dedup belong to TV1/TV2"}
    config = load_config(args.config)
    # Set before CUDA initialization for deterministic CUDA matrix multiplication.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    from .scoring import score_to_directory
    if args.command == "smoke":
        if not all(row["synthetic"] for row in rows):
            raise ValueError("smoke only accepts explicitly synthetic fixtures")
        from .smoke import make_smoke_backend
        tokenizer, model, model_metadata = make_smoke_backend(rows)
        device = "cpu"
    else:
        from .models import load_huggingface
        if config.get("model_revision") != args.revision.lower():
            raise ValueError("--revision must match model_revision in the shared protocol config")
        tokenizer, model, model_metadata = load_huggingface(config["model_id"], args.revision, args.device,
                                                          cache_dir=args.cache_dir,
                                                          local_files_only=args.local_files_only,
                                                          attn_implementation=config.get("attn_implementation", "sdpa"))
        device = args.device
    metadata = score_to_directory(rows, tokenizer, model, model_metadata, config, args.output,
                                  input_sha256=file_digest(args.input), exclusion_sha256=exclusion_sha,
                                  device=device, resume=args.resume)
    result = {key: metadata[key] for key in ("run_id", "status", "synthetic_run", "scored_candidates")}
    result["output"] = str(Path(args.output).resolve())
    if args.command == "smoke":
        result["warning"] = "Synthetic plumbing check only; no Qwen model or real TV2 data was evaluated"
        write_json(Path(args.output) / "smoke_summary.json", result)
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        print(json.dumps(run(args), ensure_ascii=False, indent=2, allow_nan=False))
    except (ValueError, OSError, ImportError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
