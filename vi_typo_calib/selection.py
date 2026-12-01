"""Token-exact, stratified sampling with matched clean anchors."""

from __future__ import annotations

import copy
import math
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

from .data import NOISE_TYPES, VARIANTS, digest, write_json
from .scoring import load_score_run

METHODS = ("clean_random", "mixed_random", "mixed_sensitive")


def allocate_quotas(total: int, weights: dict[str, int]) -> dict[str, int]:
    """Largest remainder, with lexical tie-breaking and exact integer arithmetic."""
    if total < 0 or not weights or any(type(w) is not int or w <= 0 for w in weights.values()):
        raise ValueError("Invalid quota total or stratum weights")
    denominator = sum(weights.values())
    quotas = {key: total * value // denominator for key, value in sorted(weights.items())}
    order = sorted(weights, key=lambda key: (-(total * weights[key] % denominator), key))
    for key in order[:total - sum(quotas.values())]:
        quotas[key] += 1
    return quotas


def top_pool(rows: list[dict], variant: str, fraction: float) -> list[dict]:
    if not rows or variant not in NOISE_TYPES or not 0 < fraction <= 1:
        raise ValueError("Invalid sensitivity pool")
    # Negative scores are valid; do not take abs(), clamp, or mix the two noise types.
    ranked = sorted(rows, key=lambda row: (-row["sensitivity"][variant], row["id"]))
    return ranked[:max(1, math.ceil(len(ranked) * fraction))]


def sample_tokens(pool, variant: str, budget: int, seed: int, namespace: str) -> list[dict]:
    if budget == 0:
        return []
    if budget < 0 or variant not in VARIANTS:
        raise ValueError("Invalid variant or budget")
    available = sum(len(row["token_ids"][variant]) for row in pool)
    if available < budget:
        raise ValueError(f"{namespace}/{variant}: only {available} tokens available for quota {budget}; "
                         "expand the pool or revise strata on validation; no repetition/fallback is allowed")
    ordered = sorted(pool, key=lambda row: row["id"])
    generator = random.Random(int(digest([seed, namespace, variant]), 16))
    generator.shuffle(ordered)
    chosen, total = [], 0
    for row in ordered:
        chosen.append(row)
        total += len(row["token_ids"][variant])
        if total >= budget:
            break
    # Trim only continuation suffixes, never the corrupted prefix. Keep >=1 target token.
    minimum = sum(row["prefix_lengths"][variant] + 1 for row in chosen)
    if minimum > budget:
        raise ValueError(f"{namespace}/{variant}: quota {budget} cannot retain all selected prefixes "
                         f"(minimum {minimum}); use larger/merged strata or revise candidate lengths")
    retained = [len(row["token_ids"][variant]) for row in chosen]
    excess = total - budget
    for index in range(len(chosen) - 1, -1, -1):
        removable = retained[index] - chosen[index]["prefix_lengths"][variant] - 1
        cut = min(excess, removable)
        retained[index] -= cut
        excess -= cut
    if excess:
        raise ValueError("Unable to meet exact token quota without changing prefixes")
    return [{
        **{key: row[key] for key in ("id", "document_id", "source", "stratum")},
        "variant": variant, "candidate_sha256": row["candidate_sha256"],
        "score": row["sensitivity"].get(variant),
        "prefix_tokens": row["prefix_lengths"][variant],
        "original_tokens": len(row["token_ids"][variant]),
        "useful_tokens": count, "continuation_tokens_kept": count - row["prefix_lengths"][variant],
        "token_ids": row["token_ids"][variant][:count],
    } for row, count in zip(chosen, retained)]


def build_manifests(rows: list[dict], metadata: dict, *, token_budget: int,
                    seeds: list[int], top_fraction: float) -> list[dict]:
    if type(token_budget) is not int or token_budget <= 0 or token_budget % 4:
        raise ValueError("Budget must be positive and divisible by 4")
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Candidate IDs must be nonempty and unique")
    if not seeds or len(set(seeds)) != len(seeds) or any(type(s) is not int for s in seeds):
        raise ValueError("Seeds must be distinct integers")
    if not 0 < top_fraction <= 1:
        raise ValueError("Invalid top_fraction")
    strata = defaultdict(list)
    for row in rows:
        for variant in VARIANTS:
            if not 0 < len(row["token_ids"][variant]) <= metadata["config"]["max_sequence_tokens"]:
                raise ValueError("Invalid calibration sequence length")
        strata[row["stratum"]].append(row)
    quarters = allocate_quotas(token_budget // 4, {name: len(pool) for name, pool in strata.items()})
    manifests = []
    for seed in seeds:
        entries = {method: [] for method in METHODS}
        pool_audit = {}
        for name, pool in sorted(strata.items()):
            quota = quarters[name]
            shared = sample_tokens(pool, "clean", 2 * quota, seed, f"shared-clean/{name}")
            entries["clean_random"].extend(sample_tokens(pool, "clean", 4 * quota, seed, f"clean-random/{name}"))
            entries["mixed_random"].extend(copy.deepcopy(shared))
            entries["mixed_sensitive"].extend(copy.deepcopy(shared))
            pool_audit[name] = {}
            for variant in NOISE_TYPES:
                high = top_pool(pool, variant, top_fraction)
                pool_audit[name][variant] = {
                    "candidate_count": len(pool), "top_count": len(high),
                    "top_ids": [row["id"] for row in high],
                    "minimum_top_score": min(row["sensitivity"][variant] for row in high),
                }
                entries["mixed_random"].extend(sample_tokens(pool, variant, quota, seed, f"random/{name}"))
                entries["mixed_sensitive"].extend(sample_tokens(high, variant, quota, seed, f"sensitive/{name}"))
        for method in METHODS:
            totals = {variant: sum(e["useful_tokens"] for e in entries[method] if e["variant"] == variant)
                      for variant in VARIANTS}
            expected = ({"clean": token_budget, "strip_diacritics": 0, "swap_adjacent": 0}
                        if method == "clean_random" else
                        {"clean": token_budget // 2, "strip_diacritics": token_budget // 4,
                         "swap_adjacent": token_budget // 4})
            if totals != expected:
                raise ValueError("Internal error: mixture token totals do not match protocol")
            manifest = {
                "schema_version": 1, "method": method, "seed": seed,
                "synthetic_run": metadata["synthetic_run"], "score_run_id": metadata["run_id"],
                "scores_sha256": metadata["scores_sha256"], "model": metadata["model"],
                "protocol_version": metadata["config"]["protocol_version"],
                "max_sequence_tokens": metadata["config"]["max_sequence_tokens"],
                "token_budget": token_budget, "token_totals": totals,
                "top_fraction": top_fraction, "stratum_quarter_quotas": quarters,
                "rounding": "largest_remainder_by_candidate_count_then_stratum_name",
                "sampling": "without_replacement_per_variant; seeded_shuffle_after_top_filter",
                "trimming": "continuation_suffix_only; preserve_entire_prefix_and_one_target",
                "top_pool_audit": pool_audit, "entries": entries[method],
            }
            manifest["manifest_sha256"] = digest(manifest)
            manifests.append(manifest)
    return manifests


def select_to_directory(score_dir, output_dir, *, token_budget=None, seeds=None, top_fraction=None):
    started = time.perf_counter()
    metadata, rows = load_score_run(score_dir)
    config = metadata["config"]
    manifests = build_manifests(rows, metadata,
                               token_budget=token_budget if token_budget is not None else config["token_budget"],
                               seeds=seeds if seeds is not None else config["seeds"],
                               top_fraction=top_fraction if top_fraction is not None else config["top_fraction"])
    output = Path(output_dir)
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Selection output {output} must be empty")
    # Complete all feasibility checks before writing any manifest.
    output.mkdir(parents=True, exist_ok=True)
    for manifest in manifests:
        write_json(output / f"{manifest['method']}.seed-{manifest['seed']}.json", manifest)
    report = {"score_run_id": metadata["run_id"], "synthetic_run": metadata["synthetic_run"],
              "manifest_count": len(manifests), "selection_seconds": time.perf_counter() - started,
              "token_budget": manifests[0]["token_budget"],
              "seeds": sorted({m["seed"] for m in manifests}),
              "candidate_count_by_stratum": dict(sorted(Counter(r["stratum"] for r in rows).items()))}
    write_json(output / "selection_summary.json", report)
    return report
