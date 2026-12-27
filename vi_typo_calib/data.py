"""Validated TV2 -> TV1 contract; no benchmark data or noise generation here."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

NOISE_TYPES = ("strip_diacritics", "swap_adjacent")
VARIANTS = ("clean", *NOISE_TYPES)


def digest(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def file_digest(path: str | Path) -> str:
    # Checkpoints exceed 1 GiB. Keep memory bounded during repeated TV3/TV4 checks.
    checksum = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def read_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            rows.append(row)
    if not rows:
        raise ValueError(f"{path}: empty JSONL file")
    return rows


def write_json(path: str | Path, value: Any) -> None:
    """Atomic replacement keeps run metadata readable after interruption."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    temporary.replace(path)


def load_config(path: str | Path) -> dict:
    config = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    for key in ("max_sequence_tokens", "continuation_tokens", "batch_size", "token_budget"):
        if type(config.get(key)) is not int or config[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if config["max_sequence_tokens"] > 512:
        raise ValueError("Protocol permits at most 512 tokens per sequence")
    if config["continuation_tokens"] >= config["max_sequence_tokens"]:
        raise ValueError("Continuation must leave room for a nonempty prefix")
    if config["token_budget"] % 4:
        raise ValueError("token_budget must be divisible by 4 for exact 50/25/25")
    fraction = config.get("top_fraction")
    if not isinstance(fraction, (int, float)) or not math.isfinite(fraction) or not 0 < fraction <= 1:
        raise ValueError("top_fraction must be in (0, 1]")
    seeds = config.get("seeds")
    if not isinstance(seeds, list) or not seeds or any(type(s) is not int for s in seeds):
        raise ValueError("seeds must be a nonempty list of integers")
    if len(seeds) != len(set(seeds)):
        raise ValueError("seeds must be unique")
    for key in ("protocol_version", "model_id"):
        if not isinstance(config.get(key), str) or not config[key]:
            raise ValueError(f"{key} is required")
    return config


def validate_candidates(rows: list[dict], excluded_documents: set[str] | None = None) -> None:
    if not rows:
        raise ValueError("Candidate pool is empty")
    seen_ids, seen_texts = set(), set()
    excluded_documents = excluded_documents or set()
    for row in rows:
        for key in ("id", "document_id", "source", "stratum", "clean_prefix", "continuation"):
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ValueError(f"{row.get('id', '?')}: nonempty {key} is required")
        name = row["id"]
        if name in seen_ids:
            raise ValueError(f"Duplicate candidate ID: {name}")
        seen_ids.add(name)
        if row.get("split") != "calibration":
            raise ValueError(f"{name}: only split=calibration is permitted, never dev/test")
        if row["document_id"] in excluded_documents:
            raise ValueError(f"{name}: document overlaps the excluded evaluation manifest")
        if type(row.get("synthetic")) is not bool:
            raise ValueError(f"{name}: synthetic must explicitly be true or false")
        prefixes = row.get("noisy_prefixes")
        if not isinstance(prefixes, dict) or set(prefixes) != set(NOISE_TYPES):
            raise ValueError(f"{name}: noisy_prefixes must contain exactly {NOISE_TYPES}")
        for variant in NOISE_TYPES:
            if not isinstance(prefixes[variant], str) or not prefixes[variant].strip():
                raise ValueError(f"{name}: empty {variant} prefix")
            if prefixes[variant] == row["clean_prefix"]:
                raise ValueError(f"{name}: {variant} does not change the prefix")
        text_key = row["clean_prefix"] + row["continuation"]
        if text_key in seen_texts:
            raise ValueError(f"{name}: exact duplicate clean passage")
        seen_texts.add(text_key)


def prepare_candidate(row: dict, tokenizer: Any, config: dict) -> dict:
    """Tokenize t ONCE, then append those exact IDs to each independently encoded x."""
    target_all = list(tokenizer.encode(row["continuation"], add_special_tokens=False))
    count = config["continuation_tokens"]
    if len(target_all) < count:
        raise ValueError(f"{row['id']}: continuation has {len(target_all)} tokens; need {count}")
    target = target_all[:count]
    texts = {"clean": row["clean_prefix"], **row["noisy_prefixes"]}
    prefixes = {name: list(tokenizer.encode(text, add_special_tokens=False))
                for name, text in texts.items()}
    special_ids = set(getattr(tokenizer, "all_special_ids", []))
    for name, ids in prefixes.items():
        if not ids:
            raise ValueError(f"{row['id']}/{name}: empty tokenized prefix")
        if len(ids) + len(target) > config["max_sequence_tokens"]:
            raise ValueError(f"{row['id']}/{name}: exceeds max sequence length; "
                             "shorten the common text window BEFORE regenerating noise")
        if any(type(token) is not int or token < 0 for token in ids + target):
            raise ValueError(f"{row['id']}: invalid token ID")
        if special_ids.intersection(ids + target):
            raise ValueError(f"{row['id']}: special tokens are not allowed in raw passages")
    for name in NOISE_TYPES:
        if prefixes[name] == prefixes["clean"]:
            raise ValueError(f"{row['id']}/{name}: noise disappears after tokenization")
    return {
        **{key: row[key] for key in ("id", "document_id", "source", "stratum", "synthetic")},
        "candidate_sha256": digest(row),
        "target_ids": target,
        "target_sha256": digest(target),
        "continuation_tokens_available": len(target_all),
        "prefix_lengths": {name: len(ids) for name, ids in prefixes.items()},
        "token_ids": {name: ids + target for name, ids in prefixes.items()},
    }
