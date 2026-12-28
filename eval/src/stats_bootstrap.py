"""Paired cluster-bootstrap statistics (grouped by passage_id) for Belebele evaluation.

Protocol (PLAN.md, Week 2 & Week 3):
  - Descriptive accuracy per (method, condition): single FP16 reference; mean +/- sample std across seeds for 4-bit methods.
  - Paired cluster bootstrap by original passage (`passage_id`): resample M passages with replacement B times
    (fixed seed), keeping all items of each sampled passage and keeping item-level pairing across methods,
    seeds, and conditions.
  - Primary G: equal weights across both errors and matched seeds. Per-condition accuracy
    differences and the common-ID subset are descriptive checks only.
  - Reports each condition's active items and the intersection of all three conditions.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.src.data_belebele import CONDITIONS, load_split  # noqa: E402
from eval.src.paired_metrics import BOOT_SEED, N_BOOT, paired_analysis, read_dev_tir
from eval.src.run_eval import validate_saved_rows
from eval.src.prompt import compute_prompt_hash, load_config  # noqa: E402
from vi_typo_calib.data import file_digest, write_json  # noqa: E402

QUANT_METHODS = ("clean_random", "mixed_random", "mixed_sensitive")


def _sample_std(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    return math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1))


def discover_completed_runs(
    results_dir: Path,
    parquet_path: Path,
    cfg: dict[str, Any],
    *,
    split: str,
    include_smoke: bool = False,
    allow_trial: bool = False,
    strict_data_sha: bool = True,
) -> tuple[dict[tuple[str, int, str], pd.DataFrame], dict[tuple[str, int, str], dict[str, Any]], dict[str, list[dict]]]:
    """Load and validate completed per-item tables for `split`, keyed by (config_id, seed, condition)."""
    ev = cfg["evaluation"]
    if split == "test":
        if ev.get("allow_test_eval") is not True or ev.get("active_split") != "test":
            raise PermissionError("TEST split is locked in the evaluation configuration.")
        policy = json.loads((ROOT / "configs/day14_protocol.json").read_bytes())
        if policy.get("test_authorized") is not True:
            raise PermissionError("Team authorization is missing.")

    expected_by_cond = {cond: load_split(parquet_path, split, cond) for cond in CONDITIONS}
    expected_prompt_hash = compute_prompt_hash(cfg)
    parquet_sha = file_digest(parquet_path)

    metas = sorted(results_dir.glob("*.meta.json"))
    if include_smoke:
        metas = [p for p in metas if p.name.endswith("__smoke.meta.json")]
    else:
        metas = [p for p in metas if not p.name.endswith("__smoke.meta.json")]

    tables: dict[tuple[str, int, str], pd.DataFrame] = {}
    meta_map: dict[tuple[str, int, str], dict[str, Any]] = {}

    for mpath in metas:
        meta = json.loads(mpath.read_text(encoding="utf-8"))
        if meta.get("status") != "complete" or meta.get("split") != split:
            continue
        if bool(meta.get("synthetic_run")) != bool(include_smoke):
            raise ValueError(f"{mpath.name}: refusing to mix synthetic_run={meta.get('synthetic_run')} with include_smoke={include_smoke}")
        if not allow_trial and meta.get("config_id") != "fp16" and meta.get("trial_run", False):
            raise ValueError(f"{mpath.name}: trial_run checkpoint is not permitted in production statistics (pass --allow-trial for Week 1 pilot)")
        if strict_data_sha and meta.get("data_sha256") != parquet_sha:
            raise ValueError(
                f"{mpath.name}: data_sha256 {meta.get('data_sha256')} != current parquet {parquet_sha}. "
                "Re-run on the current parquet or pass --allow-historical-parquet for legacy inspection."
            )
        if not include_smoke and meta.get("model_revision") != cfg["model"]["revision"]:
            raise ValueError(f"{mpath.name}: model revision mismatch")
        if meta.get("prompt_hash") != expected_prompt_hash:
            raise ValueError(f"{mpath.name}: prompt_hash mismatch ({meta.get('prompt_hash')} != {expected_prompt_hash})")

        jsonl_path = mpath.with_name(mpath.name.replace(".meta.json", ".jsonl"))
        if not jsonl_path.exists() or file_digest(jsonl_path) != meta.get("jsonl_sha256"):
            raise ValueError(f"{mpath.name}: jsonl missing or SHA-256 mismatch")

        rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        df = pd.DataFrame(rows)
        cond = str(meta["condition"])
        exp_items = expected_by_cond[cond]
        exp_ids = [it["item_id"] for it in exp_items]
        if (
            not strict_data_sha
            and not df.empty
            and df["item_id"].is_unique
            and len(df) > len(exp_ids)
            and set(exp_ids).issubset(set(df["item_id"]))
        ):
            df = df[df["item_id"].isin(exp_ids)].copy()
            meta = {**meta, "historical_filtered_from": len(rows), "historical_filtered_to": int(len(df))}
        if len(df) != len(exp_ids) or not df["item_id"].is_unique or set(df["item_id"]) != set(exp_ids):
            raise ValueError(f"{mpath.name}: item_id set does not match split={split!r}, condition={cond!r}")
        validate_saved_rows(df.to_dict("records"), exp_items, meta)
        key = (str(meta["config_id"]), int(meta["seed"]), cond)
        if key in tables:
            raise ValueError(f"Duplicate completed run for {key}")
        tables[key] = df.sort_values("item_id").set_index("item_id")
        meta_map[key] = meta

    return tables, meta_map, expected_by_cond


def _cluster_counts(
    tables: dict[tuple[str, int, str], pd.DataFrame],
    run_keys: list[tuple[str, int, str]],
    allowed_items: list[dict],
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Aggregate item counts and correct counts per passage cluster (sorted by passage_id).

    Returns:
      passage_ids: sorted unique passage IDs (length M)
      n_per_cluster: float64 array of shape (M,)
      correct_per_cluster: float64 array of shape (M, R) aligned with `run_keys`
    """
    item_order = [it["item_id"] for it in sorted(allowed_items, key=lambda x: x["item_id"])]
    item_to_passage = {it["item_id"]: it["passage_id"] for it in allowed_items}
    passage_ids = sorted({item_to_passage[iid] for iid in item_order})
    pid_index = {pid: idx for idx, pid in enumerate(passage_ids)}
    m_clusters = len(passage_ids)

    n_per_cluster = np.zeros(m_clusters, dtype=np.float64)
    for iid in item_order:
        n_per_cluster[pid_index[item_to_passage[iid]]] += 1.0

    correct_matrix = np.zeros((m_clusters, len(run_keys)), dtype=np.float64)
    for col, rkey in enumerate(run_keys):
        series = tables[rkey].loc[item_order, "correct"].astype(np.float64).to_numpy()
        for iid, val in zip(item_order, series):
            correct_matrix[pid_index[item_to_passage[iid]], col] += val

    return passage_ids, n_per_cluster, correct_matrix


def draw_cluster_weights(n_clusters: int, n_boot: int, seed: int) -> np.ndarray:
    """Draw B independent multinomial passage-resample weight vectors of length M summing to M."""
    if n_clusters < 2:
        raise ValueError(f"Cluster bootstrap requires >= 2 passages, got {n_clusters}")
    if n_boot < 100:
        raise ValueError(f"n_boot must be >= 100 for confidence intervals, got {n_boot}")
    rng = np.random.default_rng(seed)
    sampled_indices = rng.integers(0, n_clusters, size=(n_boot, n_clusters))
    weights = np.zeros((n_boot, n_clusters), dtype=np.float64)
    rows = np.arange(n_boot)[:, None]
    np.add.at(weights, (rows, sampled_indices), 1.0)
    return weights


def _summarize_boot_delta(point: float, replicates: np.ndarray, per_seed: dict[int, float] | None = None) -> dict[str, Any]:
    ci_low, ci_high = np.quantile(replicates, [0.025, 0.975]).tolist()
    return {
        "point": float(point),
        "boot_mean": float(replicates.mean()),
        "boot_se": float(replicates.std(ddof=1)),
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "per_seed": {str(k): float(v) for k, v in sorted(per_seed.items())} if per_seed else None,
    }


def compute_subset_statistics(
    tables: dict[tuple[str, int, str], pd.DataFrame],
    subset_items_by_cond: dict[str, list[dict]],
    *,
    subset_name: str,
    fp16_seed: int,
    target_seeds: list[int],
    n_boot: int,
    boot_seed: int,
) -> dict[str, Any]:
    """Compute descriptive stats and paired cluster bootstrap CIs on one item-subset definition."""
    descriptive: list[dict[str, Any]] = []
    contrasts: list[dict[str, Any]] = []

    # Shared passage list across conditions when subset is common_ids (or per-condition otherwise)
    boot_acc_by_key: dict[tuple[str, int, str], np.ndarray] = {}
    point_acc_by_key: dict[tuple[str, int, str], float] = {}
    cluster_meta_by_cond: dict[str, dict[str, int]] = {}

    # If all conditions share identical passage sets, draw ONE weight matrix so cross-condition
    # difference-in-differences preserves passage pairing across conditions too!
    passage_lists = {
        cond: sorted({it["passage_id"] for it in items})
        for cond, items in subset_items_by_cond.items()
    }
    first_pids = next(iter(passage_lists.values()))
    shared_weights = (
        draw_cluster_weights(len(first_pids), n_boot, boot_seed)
        if all(pids == first_pids for pids in passage_lists.values())
        else None
    )

    for cond in CONDITIONS:
        items = subset_items_by_cond[cond]
        cond_keys = sorted([k for k in tables if k[2] == cond])
        if not cond_keys:
            continue
        pids, n_vec, c_mat = _cluster_counts(tables, cond_keys, items)
        cluster_meta_by_cond[cond] = {"n_passages": len(pids), "n_items": int(n_vec.sum())}
        weights = shared_weights if shared_weights is not None else draw_cluster_weights(len(pids), n_boot, boot_seed)

        denom = weights @ n_vec                           # shape (B,)
        numer = weights @ c_mat                           # shape (B, R)
        boot_accs = numer / denom[:, None]                # shape (B, R)
        obs_accs = c_mat.sum(axis=0) / n_vec.sum()        # shape (R,)

        for idx, rkey in enumerate(cond_keys):
            boot_acc_by_key[rkey] = boot_accs[:, idx]
            point_acc_by_key[rkey] = float(obs_accs[idx])

        # 1. Descriptive summary for FP16
        fp_key = ("fp16", fp16_seed, cond)
        if fp_key in point_acc_by_key:
            p_fp = point_acc_by_key[fp_key]
            ci_l, ci_h = np.quantile(boot_acc_by_key[fp_key], [0.025, 0.975]).tolist()
            descriptive.append({
                "subset": subset_name,
                "condition": cond,
                "method": "fp16",
                "n_seeds": 1,
                "seeds_present": [fp16_seed],
                "n_passages": len(pids),
                "n_items": int(n_vec.sum()),
                "mean_accuracy": p_fp,
                "std_accuracy": 0.0,
                "min_accuracy": p_fp,
                "max_accuracy": p_fp,
                "ci95_low": float(ci_l),
                "ci95_high": float(ci_h),
                "per_seed_accuracy": {str(fp16_seed): p_fp},
            })

        # 2. Descriptive summary for quantized methods
        avail_seeds_by_method: dict[str, list[int]] = {}
        for method in QUANT_METHODS:
            present = [s for s in target_seeds if (method, s, cond) in point_acc_by_key]
            if not present:
                continue
            avail_seeds_by_method[method] = present
            vals = [point_acc_by_key[(method, s, cond)] for s in present]
            mean_boot = sum(boot_acc_by_key[(method, s, cond)] for s in present) / len(present)
            ci_l, ci_h = np.quantile(mean_boot, [0.025, 0.975]).tolist()
            descriptive.append({
                "subset": subset_name,
                "condition": cond,
                "method": method,
                "n_seeds": len(present),
                "seeds_present": present,
                "n_passages": len(pids),
                "n_items": int(n_vec.sum()),
                "mean_accuracy": float(sum(vals) / len(vals)),
                "std_accuracy": _sample_std(vals),
                "min_accuracy": float(min(vals)),
                "max_accuracy": float(max(vals)),
                "ci95_low": float(ci_l),
                "ci95_high": float(ci_h),
                "per_seed_accuracy": {str(s): point_acc_by_key[(method, s, cond)] for s in present},
            })

        # 3. Pairwise method contrasts within this condition (paired across items AND matched seeds)
        method_pairs = [
            ("S_minus_R", "mixed_sensitive", "mixed_random"),
            ("R_minus_C", "mixed_random", "clean_random"),
            ("sensitive_vs_clean_calib", "mixed_sensitive", "clean_random"),
        ]
        for rq_tag, m_a, m_b in method_pairs:
            common_seeds = [
                s for s in target_seeds
                if (m_a, s, cond) in point_acc_by_key and (m_b, s, cond) in point_acc_by_key
            ]
            if not common_seeds:
                continue
            per_seed_diff = {s: point_acc_by_key[(m_a, s, cond)] - point_acc_by_key[(m_b, s, cond)] for s in common_seeds}
            point_diff = sum(per_seed_diff.values()) / len(common_seeds)
            boot_diff = sum(
                boot_acc_by_key[(m_a, s, cond)] - boot_acc_by_key[(m_b, s, cond)]
                for s in common_seeds
            ) / len(common_seeds)
            contrasts.append({
                "subset": subset_name,
                "condition": cond,
                "contrast_id": rq_tag,
                "lhs": m_a,
                "rhs": m_b,
                "seeds_used": common_seeds,
                "n_passages": len(pids),
                "n_items": int(n_vec.sum()),
                **_summarize_boot_delta(point_diff, boot_diff, per_seed_diff),
            })

        # 4. Descriptive contrasts: each quantized method (mean across available seeds) minus FP16
        if fp_key in point_acc_by_key:
            for method in QUANT_METHODS:
                present = avail_seeds_by_method.get(method, [])
                if not present:
                    continue
                per_seed_diff = {s: point_acc_by_key[(method, s, cond)] - point_acc_by_key[fp_key] for s in present}
                point_diff = sum(per_seed_diff.values()) / len(present)
                boot_diff = (
                    sum(boot_acc_by_key[(method, s, cond)] for s in present) / len(present)
                    - boot_acc_by_key[fp_key]
                )
                contrasts.append({
                    "subset": subset_name,
                    "condition": cond,
                    "contrast_id": "quant_minus_fp16",
                    "lhs": method,
                    "rhs": "fp16",
                    "seeds_used": present,
                    "n_passages": len(pids),
                    "n_items": int(n_vec.sum()),
                    **_summarize_boot_delta(point_diff, boot_diff, per_seed_diff),
                })

    # Cross-error comparisons use the intersection only. D is clean minus noisy.
    noise_drops = []
    if subset_name == "common_3conditions" and shared_weights is not None:
        for noisy in CONDITIONS[1:]:
            for method in ("fp16", *QUANT_METHODS):
                seeds = [fp16_seed] if method == "fp16" else target_seeds
                paired = [((method, s, "clean"), (method, s, noisy)) for s in seeds
                          if (method, s, "clean") in point_acc_by_key and (method, s, noisy) in point_acc_by_key]
                if not paired:
                    continue
                drops = {a[1]: point_acc_by_key[a] - point_acc_by_key[b] for a, b in paired}
                boot = np.mean([boot_acc_by_key[a] - boot_acc_by_key[b] for a, b in paired], axis=0)
                noise_drops.append({
                    "subset": subset_name, "method": method, "noisy_condition": noisy,
                    "baseline_condition": "clean", "seeds_used": list(drops),
                    "n_passages": len(first_pids), "n_items": len(subset_items_by_cond[noisy]),
                    **_summarize_boot_delta(sum(drops.values()) / len(drops), boot, drops),
                })

    return {
        "subset": subset_name,
        "clusters_by_condition": cluster_meta_by_cond,
        "descriptive": descriptive,
        "contrasts": contrasts,
        "noise_drops": noise_drops,
    }


def run_bootstrap_analysis(
    results_dir: str | Path,
    parquet_path: str | Path,
    cfg: dict[str, Any],
    *,
    split: str = "dev",
    n_boot: int = N_BOOT,
    boot_seed: int = BOOT_SEED,
    paired_csv: Path | None = None,
    seeds: list[int] | None = None,
    include_smoke: bool = False,
    allow_trial: bool = False,
    strict_data_sha: bool = True,
) -> dict[str, Any]:
    """Run full paired cluster-bootstrap analysis on per-condition and 3-condition-intersection sets."""
    res_path, pq_path = Path(results_dir), Path(parquet_path)
    tables, meta_map, expected_by_cond = discover_completed_runs(
        res_path, pq_path, cfg,
        split=split, include_smoke=include_smoke,
        allow_trial=allow_trial, strict_data_sha=strict_data_sha,
    )
    if not tables:
        raise ValueError(f"No completed evaluation runs found in {res_path} for split={split!r} (include_smoke={include_smoke})")

    ev = cfg["evaluation"]
    fp16_seed = int(ev["fp16_reference_seed"])
    target_seeds = list(seeds) if seeds is not None else [int(s) for s in ev["seeds"]]

    if not target_seeds or len(set(target_seeds)) != len(target_seeds) or not set(target_seeds) <= set(ev["seeds"]):
        raise ValueError("Expected distinct configured seeds")
    expected_keys = {(m, s, c) for m in QUANT_METHODS for s in target_seeds for c in CONDITIONS}
    expected_keys.update(("fp16", fp16_seed, c) for c in CONDITIONS)
    trial = any(m.get("trial_run") for m in meta_map.values())
    if not include_smoke and not trial:
        checkpoints = {}
        for (method, seed, _), meta in meta_map.items():
            if method == "fp16":
                continue
            run_id = meta.get("quant_run_id")
            if (not run_id or meta.get("trial_run") is not False or meta.get("calibration_seed") != seed
                    or checkpoints.setdefault((method, seed), run_id) != run_id):
                raise ValueError(f"Unverified or inconsistent checkpoint for {method} seed {seed}")
        if len(set(checkpoints.values())) != len(checkpoints):
            raise ValueError("Different methods and seeds must have distinct checkpoints")
    tir, tir_sha = None, None
    if split == "dev" and not include_smoke:
        tir, tir_sha = read_dev_tir(ROOT / cfg["data"]["tv2_dir"], expected_by_cond)
    elif split == "test" and not include_smoke:
        # Share TV1/TV2's pinned, question-only tokenizer. Never substitute dev counts.
        from scripts.tv1_week3 import question_features
        features, tir_sha = question_features(split, expected_by_cond)
        tir = features["tir"]
    passages = {it["passage_id"] for group in expected_by_cond.values() for it in group}
    paired = paired_analysis(tables, expected_by_cond, draw_cluster_weights(len(passages), n_boot, boot_seed),
                             fp16_seed, target_seeds, tir, paired_csv)
    paired["tir_sha256"] = tir_sha
    paired["full_seed_scope"] = set(target_seeds) == set(ev["seeds"])
    if not paired["full_seed_scope"] or include_smoke or trial or not strict_data_sha:
        paired["preview_G"] = paired.pop("G")
        paired["G"] = None

    common_ids = set.intersection(*(set(it["item_id"] for it in expected_by_cond[c]) for c in CONDITIONS))
    common_by_cond = {
        c: [it for it in expected_by_cond[c] if it["item_id"] in common_ids]
        for c in CONDITIONS
    }

    per_condition_stats = compute_subset_statistics(
        tables, expected_by_cond,
        subset_name="per_condition_all",
        fp16_seed=fp16_seed, target_seeds=target_seeds,
        n_boot=n_boot, boot_seed=boot_seed,
    )
    common_id_stats = compute_subset_statistics(
        tables, common_by_cond,
        subset_name="common_3conditions",
        fp16_seed=fp16_seed, target_seeds=target_seeds,
        n_boot=n_boot, boot_seed=boot_seed,
    )

    any_meta = next(iter(meta_map.values()))
    parquet_sha = file_digest(pq_path)
    expected_total_runs = len(expected_keys)
    return {
        "schema_version": 2,
        "paired": paired,
        "protocol_version": cfg["protocol_version"],
        "split": split,
        "synthetic_run": bool(include_smoke),
        "contains_trial_runs": any(bool(m.get("trial_run")) for m in meta_map.values()),
        "tv2_data_status": any_meta.get("tv2_data_status"),
        "analysis_data_status": expected_by_cond["clean"][0]["split_status"],
        "split_status": any_meta.get("split_status"),
        "data_sha256": any_meta.get("data_sha256"),
        "current_parquet_sha256": parquet_sha,
        "parquet_sha_matches": all(m.get("data_sha256") == parquet_sha for m in meta_map.values()),
        "historical_subset_filtered": any("historical_filtered_from" in m for m in meta_map.values()),
        "prompt_hash": compute_prompt_hash(cfg),
        "model_revision": cfg["model"]["revision"],
        "bootstrap": {
            "method": "paired_cluster_bootstrap_by_passage_id",
            "n_boot": int(n_boot),
            "seed": int(boot_seed),
            "confidence_level": 0.95,
            "ci_type": "percentile_2.5_97.5",
        },
        "fp16_reference_seed": fp16_seed,
        "target_seeds": target_seeds,
        "n_runs_loaded": len(tables),
        "expected_full_matrix_runs": expected_total_runs,
        "matrix_complete": expected_keys == set(tables),
        "common_3condition_items": len(common_ids),
        "runs_included": [
            {
                "config_id": k[0],
                "seed": k[1],
                "condition": k[2],
                "n_items": int(len(df)),
                "accuracy": float(df["correct"].mean()),
                "jsonl_sha256": meta_map[k].get("jsonl_sha256"),
                "quant_run_id": meta_map[k].get("quant_run_id"),
            }
            for k, df in sorted(tables.items())
        ],
        "per_condition_all": per_condition_stats,
        "common_3conditions": common_id_stats,
    }


def write_bootstrap_csv(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for sub_key in ("per_condition_all", "common_3conditions"):
        sub = report[sub_key]
        for d in sub["descriptive"]:
            rows.append({
                "record_type": "descriptive",
                "subset": d["subset"],
                "condition": d["condition"],
                "name": d["method"],
                "lhs": d["method"],
                "rhs": "",
                "n_seeds": d["n_seeds"],
                "seeds": ",".join(map(str, d["seeds_present"])),
                "n_passages": d["n_passages"],
                "n_items": d["n_items"],
                "estimate": round(d["mean_accuracy"], 6),
                "std_across_seeds": round(d["std_accuracy"], 6),
                "boot_se": "",
                "ci95_low": round(d["ci95_low"], 6),
                "ci95_high": round(d["ci95_high"], 6),
            })
        for c in sub["contrasts"]:
            rows.append({
                "record_type": "contrast",
                "subset": c["subset"],
                "condition": c["condition"],
                "name": c["contrast_id"],
                "lhs": c["lhs"],
                "rhs": c["rhs"],
                "n_seeds": len(c["seeds_used"]),
                "seeds": ",".join(map(str, c["seeds_used"])),
                "n_passages": c["n_passages"],
                "n_items": c["n_items"],
                "estimate": round(c["point"], 6),
                "std_across_seeds": _sample_std(list((c["per_seed"] or {}).values())),
                "boot_se": round(c["boot_se"], 6),
                "ci95_low": round(c["ci95_low"], 6),
                "ci95_high": round(c["ci95_high"], 6),
            })
    paired = report["paired"]
    for kind, section in [*paired["by_error"].items(), ("both", {"G": paired["G"]})]:
        for name, estimate in section.items():
            if not isinstance(estimate, dict) or "point" not in estimate:
                continue
            seeds = estimate.get("per_seed") or [str(report["fp16_reference_seed"])]
            rows.append(dict(record_type="paired", subset="error_specific_pairs", condition=kind,
                             name=name, n_seeds=len(seeds), seeds=",".join(seeds),
                             n_passages=section.get("n_passages", paired["n_passages"]), n_items=section.get("n_pairs", ""),
                             estimate=estimate["point"], std_across_seeds=estimate.get("sample_sd"),
                             ci95_low=estimate["ci95_low"], ci95_high=estimate["ci95_high"]))
    fields = [
        "record_type", "subset", "condition", "name", "lhs", "rhs",
        "n_seeds", "seeds", "n_passages", "n_items",
        "estimate", "std_across_seeds", "boot_se", "ci95_low", "ci95_high",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def render_bootstrap_markdown(report: dict[str, Any]) -> str:
    b = report["bootstrap"]
    lines = [f"# Thống kê & Paired Cluster Bootstrap ({report['split'].upper()})\n\n"]
    if report["synthetic_run"]:
        lines.append("> **SMOKE TEST (`synthetic_run=true`)**: Sinh từ mô hình đồ chơi CPU để kiểm chứng mã thống kê, KHÔNG phải kết quả Qwen/AWQ thật.\n\n")
    if report["split"] == "dev":
        lines.append("> **Lưu ý giao thức**: Kết quả trên tập `dev` (validation) chỉ phục vụ kiểm tra chất lượng và biểu đồ thử Tuần 2, không dùng làm kết luận kiểm thử cuối cùng.\n\n")
    if not report["parquet_sha_matches"]:
        extra_note = (
            " Đã lọc về đúng danh sách ID hiện hành trong `active_manifest.jsonl` (khớp nội dung và hash từng câu giữ lại)."
            if report.get("historical_subset_filtered")
            else ""
        )
        lines.append(
            f"> **CẢNH BÁO TRUY VẾT**: `data_sha256` trong metadata cũ chưa khớp file Parquet hiện tại — "
            f"chỉ dùng để tham khảo lịch sử cho đến khi chạy lại đồng bộ.{extra_note}\n\n"
        )

    lines.extend([
        f"- **Model revision**: `{report['model_revision']}`; `prompt_hash`: `{report['prompt_hash']}`\n",
        f"- **Dữ liệu dùng để phân tích** · `{report['analysis_data_status']}`\n",
        f"- **Dữ liệu khi tạo dự đoán** · `{report['tv2_data_status']}` (`{report['split_status']}`)\n",
        f"- **Số lượt đã nạp**: `{report['n_runs_loaded']} / {report['expected_full_matrix_runs']}` "
        f"(`matrix_complete={report['matrix_complete']}`, seeds mục tiêu `{report['target_seeds']}`)\n",
        f"- **Bootstrap**: `{b['method']}`, `B={b['n_boot']}`, `seed={b['seed']}`, CI 95% (`{b['ci_type']}`)\n",
        f"- **Số câu giao cả 3 điều kiện**: `{report['common_3condition_items']}`\n\n",
    ])

    paired = report["paired"]
    if paired.get("G"):
        g = paired["G"]
        lines.extend([
            "## Chỉ số chính và phân tích ghép cặp theo PLAN\n\n",
            f"**G = {100*g['point']:+.2f} điểm phần trăm** với CI 95% "
            f"[{100*g['ci95_low']:+.2f}, {100*g['ci95_high']:+.2f}]. "
            "Mỗi lỗi và mỗi seed có trọng số như nhau. "
            f"Độ lệch chuẩn mẫu giữa ba seed bằng {100*g['sample_sd']:.2f} điểm phần trăm.\n\n",
            "| Seed | S − R bỏ dấu | S − R đảo ký tự | G theo seed |\n| --- | ---: | ---: | ---: |\n",
        ])
        errors = paired["by_error"]
        for seed, score in g["per_seed"].items():
            diff = [a["G_T"]["per_seed"][seed] for a in errors.values()]
            lines.append(f"| {seed} | {diff[0]*100:+.2f} | {diff[1]*100:+.2f} | {score*100:+.2f} |\n")
        lines.extend([
            "\nCùng một lần rút từ toàn bộ đoạn văn cho hai lỗi, tính lại mẫu số riêng từng lỗi. "
            "Các bảng mô tả bên dưới có thể khác nhẹ về CI vì lấy mẫu riêng từng điều kiện.\n\n",
            "| Lỗi | Cặp | Phép đo | Ước lượng | CI 95% |\n| --- | ---: | --- | ---: | --- |\n",
        ])
        for kind, section in errors.items():
            for metric, label, scale in (
                ("H1a_margin_drop", "Giảm biên nhãn đúng F", 1), ("H1b_spearman", "Spearman TIR và giảm biên F", 1),
                ("H2_D_C_minus_D_F", "D_C − D_F (pp)", 100), ("D_C_minus_D_R", "D_C − D_R (pp)", 100),
                ("G_T", "S − R (pp)", 100), ("B_T", "D_R − D_S (pp)", 100),
            ):
                if metric not in section:
                    continue
                effect = section[metric]
                fmt = lambda x: f"{scale*x:+.3f}" if x is not None else "không xác định"
                lines.append(f"| {kind} | {section['n_pairs']} | {label} | {fmt(effect['point'])} | "
                             f"[{fmt(effect['ci95_low'])}, {fmt(effect['ci95_high'])}] |\n")
        lines.extend([
            "\n### Thay đổi quyết định từ câu chuẩn sang câu nhiễu\n\n",
            "| Lỗi | Mô hình.seed | Cặp | Đúng → sai | Sai → đúng | Sai → sai khác | Giữ đáp án | Giữ đáp án và giảm biên | Hòa trên câu nhiễu |\n",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n",
        ])
        for kind, section in errors.items():
            for name, run in section["runs"].items():
                lines.append(f"| {kind} | {name} | {section['n_pairs']} | {run['correct_to_wrong']} | "
                             f"{run['wrong_to_correct']} | {run['wrong_to_other_wrong']} | "
                             f"{run['CR']:.2%} | {run['margin_down_same_pred']} | {run['noisy_ties']} |\n")
        lines.append("\n")

    for title, key in (
        ("1. Bảng chính theo từng điều kiện (`per_condition_all`)", "per_condition_all"),
        ("2. Bảng đối chiếu trên tập giao 3 điều kiện (`common_3conditions`)", "common_3conditions"),
    ):
        sub = report[key]
        lines.append(f"## {title}\n\n### Accuracy mô tả (Mean ± SD qua các seed hiện có, kèm Cluster Bootstrap CI 95%)\n\n")
        lines.append("| Điều kiện | Cấu hình | Seeds | Đoạn văn | Số câu | Accuracy (Mean ± SD) | CI 95% |\n")
        lines.append("| --- | --- | --- | ---: | ---: | ---: | --- |\n")
        for d in sub["descriptive"]:
            acc_str = (
                f"{d['mean_accuracy']*100:.2f}%"
                if d["method"] == "fp16" or d["n_seeds"] < 2
                else f"{d['mean_accuracy']*100:.2f}% ± {d['std_accuracy']*100:.2f}%"
            )
            lines.append(
                f"| `{d['condition']}` | `{d['method']}` | `{d['seeds_present']}` | {d['n_passages']} | {d['n_items']} | "
                f"{acc_str} | [{d['ci95_low']*100:.2f}%, {d['ci95_high']*100:.2f}%] |\n"
            )

        lines.append("\n### Phép so sánh có ghép cặp (Paired Contrasts — đơn vị: điểm phần trăm, pp)\n\n")
        if not sub["contrasts"]:
            lines.append("_Chưa có lượt lượng tử hóa 4-bit nào trong thư mục kết quả để tính chênh lệch cặp (chờ checkpoint TV3)._\n\n")
        else:
            lines.append("| Điều kiện | Phép so sánh | LHS − RHS | Seeds | Δ (pp) | Boot SE (pp) | CI 95% (pp) |\n")
            lines.append("| --- | --- | --- | --- | ---: | ---: | --- |\n")
            for c in sub["contrasts"]:
                lines.append(
                    f"| `{c['condition']}` | `{c['contrast_id']}` | `{c['lhs']} - {c['rhs']}` | `{c['seeds_used']}` | "
                    f"{c['point']*100:+.2f} | {c['boot_se']*100:.2f} | [{c['ci95_low']*100:+.2f}, {c['ci95_high']*100:+.2f}] |\n"
                )
            lines.append("\n")

    if report["common_3conditions"]["noise_drops"]:
        lines.append("## 3. Mức suy giảm do nhiễu trên tập giao 3 điều kiện (`Acc_clean - Acc_noisy`, pp)\n\n")
        lines.append("| Cấu hình | Điều kiện nhiễu | Seeds | D (pp) | CI 95% (pp) |\n")
        lines.append("| --- | --- | --- | ---: | --- |\n")
        for nd in report["common_3conditions"]["noise_drops"]:
            lines.append(
                f"| `{nd['method']}` | `{nd['noisy_condition']}` | `{nd['seeds_used']}` | "
                f"{nd['point']*100:+.2f} | [{nd['ci95_low']*100:+.2f}, {nd['ci95_high']*100:+.2f}] |\n"
            )
        lines.append("\n")

    lines.append(
        "_Ghi chú diễn giải (PLAN.md)_: Ba seed (`17, 42, 2026`) chỉ mô tả độ dao động thực nghiệm của chọn mẫu hiệu chuẩn, "
        "mức khái quát còn hạn chế. Mọi chênh lệch nhỏ hoặc âm đều giữ nguyên và báo cáo đầy đủ theo bằng chứng.\n"
    )
    return "".join(lines)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    ap = argparse.ArgumentParser(description="Paired passage-cluster bootstrap statistics for TV4.")
    ap.add_argument("--config", default=str(ROOT / "eval" / "config" / "eval.yaml"))
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--results-dir", default=None)
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--allow-test", "--allow_test", action="store_true")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--boot-seed", type=int, default=BOOT_SEED)
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--include-smoke", action="store_true")
    ap.add_argument("--allow-trial", action="store_true")
    ap.add_argument("--allow-historical-parquet", action="store_true",
                    help="Allow legacy runs whose data_sha256 predates parquet re-serialization (flagged in output)")
    ap.add_argument("--out-dir", default=str(ROOT / "eval" / "results" / "stats"))
    ap.add_argument("--qa-md", default=None, help="Optional extra markdown copy path (e.g. eval/qa/week2_dev_bootstrap.md)")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    if args.split == "test":
        from eval.src.week3 import preflight
        preflight(cfg, "test", args.allow_test)

    default_res = ROOT / cfg["paths"]["per_item"]
    if args.results_dir is not None:
        res_dir = Path(args.results_dir)
    elif (
        args.allow_historical_parquet
        and not any(default_res.glob("*.meta.json"))
        and (ROOT / "eval" / "results" / "per_item").exists()
    ):
        res_dir = ROOT / "eval" / "results" / "per_item"
    else:
        res_dir = default_res

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"__{args.split}" + ("__smoke" if args.include_smoke else "")
    stem = f"bootstrap{suffix}"
    report = run_bootstrap_analysis(
        res_dir,
        args.dataset or ROOT / cfg["data"]["parquet"],
        cfg,
        split=args.split,
        n_boot=args.n_boot,
        paired_csv=out_dir / f"pairs{suffix}.csv",
        boot_seed=args.boot_seed,
        seeds=args.seeds,
        include_smoke=args.include_smoke,
        allow_trial=args.allow_trial,
        strict_data_sha=not args.allow_historical_parquet,
    )

    json_path = out_dir / f"{stem}.json"
    csv_path = out_dir / f"{stem}.csv"
    md_path = out_dir / f"{stem}.md"

    write_json(json_path, report)
    write_bootstrap_csv(csv_path, report)
    md_text = render_bootstrap_markdown(report)
    md_path.write_text(md_text, encoding="utf-8", newline="\n")
    if args.qa_md:
        qa_path = Path(args.qa_md)
        qa_path.parent.mkdir(parents=True, exist_ok=True)
        qa_path.write_text(md_text, encoding="utf-8", newline="\n")

    print(json.dumps({
        "split": report["split"],
        "n_runs_loaded": report["n_runs_loaded"],
        "matrix_complete": report["matrix_complete"],
        "synthetic_run": report["synthetic_run"],
        "json": str(json_path),
        "csv": str(csv_path),
        "md": str(md_path),
    }, ensure_ascii=False))
    return report


if __name__ == "__main__":
    main()
