"""Token-exact adapter from TV1 calibration manifests to AWQ calibration inputs."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from vi_typo_calib.data import VARIANTS, digest

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "config" / "awq_w4a16.json"


def load_quant_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load and validate TV3 quantization configuration JSON."""
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    cfg = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
    for key in ("protocol_version", "model_id", "model_revision", "dtype", "attn_implementation"):
        if not isinstance(cfg.get(key), str) or not cfg[key]:
            raise ValueError(f"Config missing non-empty string field: {key}")
    if type(cfg.get("max_sequence_tokens")) is not int or not 1 <= cfg["max_sequence_tokens"] <= 512:
        raise ValueError("max_sequence_tokens must be an int in [1, 512]")
    if type(cfg.get("expected_token_budget")) is not int or cfg["expected_token_budget"] <= 0:
        raise ValueError("expected_token_budget must be a positive integer")
    q = cfg.get("quantization")
    if not isinstance(q, dict) or not q.get("backend") or not q.get("scheme"):
        raise ValueError("quantization block must specify backend and scheme")
    if not re.fullmatch(r"[0-9a-f]{40}", cfg["model_revision"]):
        raise ValueError("model_revision must be a pinned 40-character commit SHA")
    if cfg["dtype"] not in ("float16", "bfloat16"):
        raise ValueError("AWQ W4A16 requires 16-bit floating point activations")
    if q.get("backend") != "llmcompressor" or q.get("method") != "awq" or q.get("scheme") != "W4A16":
        raise ValueError("This runner requires llmcompressor AWQ W4A16")
    if type(q.get("group_size")) is not int or q["group_size"] <= 0 or type(q.get("symmetric")) is not bool:
        raise ValueError("Explicit positive group_size and boolean symmetric are required")
    if q.get("targets") != ["Linear"] or q.get("ignore") != ["lm_head"]:
        raise ValueError("Protocol quantizes Linear layers and excludes lm_head")
    return cfg


def load_and_validate_manifest(
    manifest_path: str | Path,
    cfg: dict[str, Any],
    *,
    allow_synthetic: bool = False,
    allow_trial: bool = False,
    limit_sequences: int | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load a TV1 selection manifest, verify integrity, and return pretokenized records.

    Preserves exact ``token_ids`` without decoding, re-tokenizing, or adding template/special tokens.
    """
    path = Path(manifest_path)
    manifest = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(manifest, dict):
        raise ValueError(f"{path}: manifest must be a JSON object")

    expected_sha = manifest.get("manifest_sha256")
    if not isinstance(expected_sha, str) or not expected_sha:
        raise ValueError(f"{path}: missing manifest_sha256")
    actual_sha = digest({k: v for k, v in manifest.items() if k != "manifest_sha256"})
    if actual_sha != expected_sha:
        raise ValueError(f"{path}: manifest_sha256 mismatch (expected {expected_sha}, got {actual_sha})")

    is_synthetic = bool(manifest.get("synthetic_run", False))
    if is_synthetic and not allow_synthetic:
        raise ValueError(f"{path}: synthetic_run=true is forbidden for real quantization")

    is_trial = bool(manifest.get("trial_run", False))
    if is_trial and not allow_trial:
        raise ValueError(f"{path}: trial_run=true is forbidden for production quantization")

    max_seq = int(cfg["max_sequence_tokens"])
    manifest_max = manifest.get("max_sequence_tokens")
    if type(manifest_max) is not int or not 1 <= manifest_max <= max_seq:
        raise ValueError(f"{path}: max_sequence_tokens={manifest_max} exceeds protocol limit {max_seq}")

    if not is_synthetic:
        model_info = manifest.get("model") or {}
        if model_info.get("model_id") != cfg["model_id"]:
            raise ValueError(
                f"{path}: model_id {model_info.get('model_id')!r} != config {cfg['model_id']!r}"
            )
        for key in ("revision", "tokenizer_revision"):
            if model_info.get(key) != cfg["model_revision"]:
                raise ValueError(f"{path}: {key} must equal pinned revision {cfg['model_revision']}")
    if not is_trial and manifest.get("method") not in cfg["methods"]:
        raise ValueError(f"{path}: unknown calibration method")
    if type(manifest.get("seed")) is not int or manifest["seed"] not in cfg["seeds"]:
        raise ValueError(f"{path}: seed must be one of {cfg['seeds']}")

    entries = manifest.get("entries")
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"{path}: manifest entries must be a non-empty list")

    seen_pairs: set[tuple[str, str]] = set()
    variant_totals = {v: 0 for v in VARIANTS}
    records: list[dict[str, Any]] = []

    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ValueError(f"{path}: entry[{idx}] must be an object")
        entry_id = entry.get("id")
        variant = entry.get("variant")
        if not isinstance(entry_id, str) or not entry_id:
            raise ValueError(f"{path}: entry[{idx}] missing id")
        if variant not in VARIANTS:
            raise ValueError(f"{path}: entry {entry_id} has invalid variant {variant!r}")
        pair = (entry_id, variant)
        if pair in seen_pairs:
            raise ValueError(f"{path}: duplicate (id, variant)={pair}")
        seen_pairs.add(pair)

        token_ids = entry.get("token_ids")
        if not isinstance(token_ids, list) or not token_ids:
            raise ValueError(f"{path}: entry {entry_id}/{variant} has empty token_ids")
        if any(type(t) is not int or t < 0 for t in token_ids):
            raise ValueError(f"{path}: entry {entry_id}/{variant} contains invalid token ID")
        if len(token_ids) > manifest_max:
            raise ValueError(f"{path}: entry {entry_id}/{variant} length {len(token_ids)} > {max_seq}")

        useful = entry.get("useful_tokens")
        prefix_tok = entry.get("prefix_tokens")
        cont_kept = entry.get("continuation_tokens_kept")
        if useful != len(token_ids):
            raise ValueError(
                f"{path}: entry {entry_id}/{variant} useful_tokens={useful} != len(token_ids)={len(token_ids)}"
            )
        if not is_trial:
            if type(prefix_tok) is not int or type(cont_kept) is not int or prefix_tok < 1 or cont_kept < 1:
                raise ValueError(f"{path}: entry {entry_id}/{variant} invalid prefix/continuation lengths")
            if prefix_tok + cont_kept != useful:
                raise ValueError(f"{path}: entry {entry_id}/{variant} prefix+continuation != useful_tokens")

        variant_totals[variant] += useful
        records.append({
            "id": entry_id,
            "variant": variant,
            "input_ids": list(token_ids),
            "attention_mask": [1] * len(token_ids),
            "useful_tokens": useful,
        })

    if manifest.get("token_totals") != variant_totals:
        raise ValueError(f"{path}: token_totals mismatch {variant_totals} vs {manifest.get('token_totals')}")
    if manifest.get("token_budget") != sum(variant_totals.values()):
        raise ValueError(f"{path}: token_budget does not match actual useful tokens")
    if not is_trial:
        budget = manifest["token_budget"]
        expected_totals = ({"clean": budget, "strip_diacritics": 0, "swap_adjacent": 0}
                           if manifest["method"] == "clean_random" else
                           {"clean": budget // 2, "strip_diacritics": budget // 4, "swap_adjacent": budget // 4})
        if variant_totals != expected_totals:
            raise ValueError(f"{path}: method token ratios must be 100/0/0 or 50/25/25")
    if not is_trial and not is_synthetic:
        expected_budget = int(cfg["expected_token_budget"])
        if manifest.get("token_budget") != expected_budget:
            raise ValueError(
                f"{path}: token_budget={manifest.get('token_budget')} != {expected_budget}"
            )
        if sum(variant_totals.values()) != expected_budget:
            raise ValueError(
                f"{path}: total useful tokens {sum(variant_totals.values())} != {expected_budget}"
            )
        if manifest.get("token_totals") != variant_totals:
            raise ValueError(f"{path}: token_totals mismatch {variant_totals} vs {manifest.get('token_totals')}")
    else:
        if manifest.get("token_totals") and manifest.get("token_totals") != variant_totals:
            raise ValueError(f"{path}: token_totals mismatch {variant_totals} vs {manifest.get('token_totals')}")

    if limit_sequences is not None:
        if not (is_trial or is_synthetic):
            raise ValueError("Cannot limit a production manifest; create an explicit trial subset instead")
        if type(limit_sequences) is not int or limit_sequences < 1:
            raise ValueError("limit_sequences must be a positive integer")
        if limit_sequences > len(records):
            raise ValueError(f"limit_sequences={limit_sequences} exceeds available entries ({len(records)})")
        records = records[:limit_sequences]

    return manifest, records


def build_padded_batch(
    records: list[dict[str, Any]],
    pad_token_id: int,
    *,
    padding_side: str = "right",
) -> dict[str, list[list[int]]]:
    """Pad pretokenized sequences so padding tokens always receive attention_mask=0."""
    if not records:
        raise ValueError("Cannot build padded batch from empty records")
    if type(pad_token_id) is not int or pad_token_id < 0:
        raise ValueError("pad_token_id must be a non-negative integer")
    if padding_side not in ("right", "left"):
        raise ValueError("padding_side must be 'right' or 'left'")

    width = max(len(r["input_ids"]) for r in records)
    batch_ids: list[list[int]] = []
    batch_mask: list[list[int]] = []
    for r in records:
        ids = r["input_ids"]
        mask = r["attention_mask"]
        pad_len = width - len(ids)
        if padding_side == "right":
            batch_ids.append(ids + [pad_token_id] * pad_len)
            batch_mask.append(mask + [0] * pad_len)
        else:
            batch_ids.append([pad_token_id] * pad_len + ids)
            batch_mask.append([0] * pad_len + mask)
    return {"input_ids": batch_ids, "attention_mask": batch_mask}


def summarize_records(manifest: dict[str, Any], records: list[dict[str, Any]]) -> dict[str, Any]:
    """Return audit counts without modifying token_ids."""
    by_variant = {v: 0 for v in VARIANTS}
    tokens_by_variant = {v: 0 for v in VARIANTS}
    for rec in records:
        by_variant[rec["variant"]] += 1
        tokens_by_variant[rec["variant"]] += rec["useful_tokens"]
    return {
        "method": manifest.get("method"),
        "seed": manifest.get("seed"),
        "synthetic_run": bool(manifest.get("synthetic_run", False)),
        "trial_run": bool(manifest.get("trial_run", False)),
        "manifest_sha256": manifest["manifest_sha256"],
        "selected_sequences": len(records),
        "selected_useful_tokens": sum(r["useful_tokens"] for r in records),
        "sequences_by_variant": by_variant,
        "tokens_by_variant": tokens_by_variant,
        "min_seq_len": min(len(r["input_ids"]) for r in records),
        "max_seq_len": max(len(r["input_ids"]) for r in records),
    }
