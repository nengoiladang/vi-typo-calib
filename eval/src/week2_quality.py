"""Week 2 run-quality matrix, checkpoint reload reproducibility check, and Day-14 protocol freeze gate."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.src.data_belebele import CONDITIONS, check_dataset, label_status, load_source, load_split  # noqa: E402
from eval.src.prompt import LABELS, compute_prompt_hash, load_config  # noqa: E402
from eval.src.paired_metrics import BOOT_SEED, N_BOOT
from eval.src.tv2_integrity import check as check_integrity
from eval.src.run_eval import run_key, validate_saved_rows  # noqa: E402
from vi_typo_calib.data import file_digest, read_jsonl, write_json  # noqa: E402
from vi_typo_calib.review import review_status  # noqa: E402

QUANT_METHODS = ("clean_random", "mixed_random", "mixed_sensitive")


def expected_matrix(cfg: dict[str, Any], stage: str = "full") -> list[tuple[str, int, str]]:
    """Expected (config_id, seed, condition) triples for Day 8-10 ('seed17') or Day 11-14 ('full')."""
    ev = cfg["evaluation"]
    fp_seed = int(ev["fp16_reference_seed"])
    seeds = [17] if stage == "seed17" else [int(s) for s in ev["seeds"]]
    slots: list[tuple[str, int, str]] = [("fp16", fp_seed, cond) for cond in CONDITIONS]
    for seed in seeds:
        for method in QUANT_METHODS:
            for cond in CONDITIONS:
                slots.append((method, seed, cond))
    return slots


def tv3_handoffs(quant_dir: Path | None, seeds: list[int]):
    """Resolve TV3 runs locally, even when Kaggle has moved the original working directory."""
    if quant_dir is None:
        return {}
    refs = json.loads((ROOT / "data/tv2/week2_manifest_refs.json").read_text(encoding="utf-8"))["runs"]
    found = {}
    progress = quant_dir / "progress_manifest.json"
    entries = {}
    if progress.is_file():
        runs = json.loads(progress.read_text(encoding="utf-8"))["runs"]
        if runs and "code" in runs[0]:  # quant.week2, including resumed attempts.
            quant_dir = quant_dir / "quant"
            for e in runs:
                path = Path(e["checkpoint"])
                if (len(path.parts) not in (3, 4) or path.parts[0] != "quant" or path.parts[1] not in refs
                        or path.name != "checkpoint" or ".." in path.parts or path.parts[1] in entries):
                    raise ValueError("Invalid or duplicate TV3 checkpoint path")
                entries[path.parts[1]] = dict(e, status="complete",
                    meta_path=path.relative_to("quant").parent / "run_meta.json")
        else:
            entries = {e["run_name"]: e for e in runs}
    for name, ref in refs.items():
        if ref["seed"] not in seeds:
            continue
        entry = entries.get(name)
        if entry and entry["status"] != "complete":
            continue
        folder = quant_dir / name
        attempts = sorted(folder.glob("attempt-*/run_meta.json"),
                          key=lambda p: int(p.parent.name.split("-")[-1]), reverse=True)
        candidates = [*attempts, folder / "run_meta.json"]
        if entry and entry.get("meta_path"):
            path = Path(entry["meta_path"])
            if not path.is_absolute():
                path = quant_dir / path
            if path.is_file() and path.resolve().is_relative_to(quant_dir.resolve()):
                candidates = [path]
        for path in candidates:
            if not path.is_file():
                continue
            meta = json.loads(path.read_text(encoding="utf-8"))
            if meta.get("status") != "complete":
                continue
            if (any(meta.get(k) != ref[k] for k in ("method", "seed", "manifest_sha256"))
                    or (entry and any(entry[k] != meta.get(k) for k in ("run_id", "manifest_sha256") if k in entry))
                    or not meta.get("checkpoint_files_sha256") or not meta.get("run_id")
                    or not (meta.get("reload_verification") or {}).get("reload_verified")
                    or meta.get("audit", {}).get("trial_run") is not False
                    or meta.get("audit", {}).get("synthetic_run")):
                raise ValueError(f"Invalid production handoff or manifest mismatch: {path}")
            found[meta["method"], meta["seed"]] = (path.parent / "checkpoint", meta)
            break
    return found


def inspect_run_slot(
    results_dir: Path,
    *,
    config_id: str,
    seed: int,
    condition: str,
    split: str,
    expected_items: list[dict],
    parquet_sha: str,
    expected_prompt_hash: str,
    expected_revision: str,
    include_smoke: bool,
    tv3_index: dict[tuple[str, int], dict[str, Any]],
) -> dict[str, Any]:
    key = run_key(config_id, seed, condition, split, smoke=include_smoke)
    meta_path = results_dir / f"{key}.meta.json"
    jsonl_path = results_dir / f"{key}.jsonl"
    csv_path = results_dir / f"{key}.csv"

    base = {
        "run_key": key,
        "config_id": config_id,
        "seed": seed,
        "condition": condition,
        "split": split,
        "expected_items": len(expected_items),
        "present": meta_path.is_file() and jsonl_path.is_file(),
        "status": "missing",
        "valid": False,
        "n_items": 0,
        "accuracy": None,
        "n_truncated": None,
        "parquet_sha_ok": False,
        "checksum_ok": False,
        "ids_and_hashes_ok": False,
        "quant_handoff_ok": config_id == "fp16",
        "quant_run_id": None,
        "peak_vram_mb": None,
        "elapsed_s": None,
        "issues": [],
    }
    if not meta_path.is_file():
        base["issues"].append("missing_meta")
        return base

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    base["status"] = str(meta.get("status", "unknown"))
    base["quant_run_id"] = meta.get("quant_run_id")
    base["peak_vram_mb"] = meta.get("peak_vram_allocated_mb")
    base["elapsed_s"] = meta.get("elapsed_seconds")

    issues: list[str] = []
    if (meta.get("config_id"), meta.get("seed"), meta.get("condition"), meta.get("split")) != (
            config_id, seed, condition, split):
        issues.append("run_identity_mismatch")
    if meta.get("status") != "complete":
        issues.append(f"status={meta.get('status')}")
    if bool(meta.get("synthetic_run")) != bool(include_smoke):
        issues.append(f"synthetic_run={meta.get('synthetic_run')}")
    if config_id != "fp16" and meta.get("trial_run", False):
        issues.append("trial_run_not_production")
    if not include_smoke and meta.get("model_revision") != expected_revision:
        issues.append("revision_mismatch")
    if meta.get("prompt_hash") != expected_prompt_hash:
        issues.append("prompt_hash_mismatch")

    parquet_ok = meta.get("data_sha256") == parquet_sha
    base["parquet_sha_ok"] = parquet_ok
    if not parquet_ok:
        issues.append("parquet_sha_mismatch")

    jsonl_ok = jsonl_path.is_file() and file_digest(jsonl_path) == meta.get("jsonl_sha256")
    csv_ok = csv_path.is_file() and file_digest(csv_path) == meta.get("csv_sha256")
    base["checksum_ok"] = bool(jsonl_ok and csv_ok)
    if not jsonl_ok:
        issues.append("jsonl_checksum_mismatch")
    if not csv_ok:
        issues.append("csv_checksum_mismatch")

    if config_id != "fp16":
        if include_smoke:
            base["quant_handoff_ok"] = True
        else:
            q_ok = (bool(meta.get("quant_run_id")) and meta.get("calibration_seed") == seed
                    and meta.get("trial_run") is False and bool(meta.get("checkpoint_files_sha256")))
            if (config_id, seed) in tv3_index:
                tv3_meta = tv3_index[(config_id, seed)]
                reload_ok = bool((tv3_meta.get("reload_verification") or {}).get("reload_verified"))
                q_ok = (
                    q_ok
                    and tv3_meta.get("model_revision") == expected_revision
                    and tv3_meta.get("status") == "complete"
                    and reload_ok
                    and meta.get("quant_run_id") == tv3_meta.get("run_id")
                    and meta.get("checkpoint_files_sha256") == tv3_meta.get("checkpoint_files_sha256")
                )
            base["quant_handoff_ok"] = q_ok
            if not q_ok:
                issues.append("quant_handoff_mismatch_or_missing")

    if jsonl_path.is_file():
        rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        base["n_items"] = len(rows)
        base["n_truncated"] = sum(bool(row.get("truncated")) for row in rows)
        try:
            validate_saved_rows(rows, expected_items, meta)
            if not rows or len(rows) != len(expected_items) or len(rows) != meta.get("n_items"):
                raise ValueError("Incomplete dev predictions")
        except (KeyError, ValueError):
            issues.append("item_or_prediction_integrity_failed")
        else:
            base["ids_and_hashes_ok"] = True
            base["accuracy"] = sum(row["correct"] for row in rows) / len(rows)
            if meta.get("accuracy") != base["accuracy"] or meta.get("n_truncated") != 0:
                issues.append("summary_mismatch")

    base["issues"] = issues
    base["valid"] = len(issues) == 0
    return base


def verify_reload_runs(
    results_dir: Path,
    reload_dir: Path | None,
    *,
    split: str = "dev",
    include_smoke: bool = False,
    min_items: int = 20,
    max_logp_tol: float = 1e-2,
) -> dict[str, Any]:
    """Compare partial re-runs on freshly reloaded checkpoints against saved full runs."""
    if reload_dir is None or not reload_dir.exists():
        return {"checked": 0, "all_ok": False, "runs": [], "note": "No reload verification directory found yet."}

    metas = sorted(reload_dir.glob("*.meta.json"))
    metas = [p for p in metas if p.name.endswith("__smoke.meta.json") == bool(include_smoke)]
    records: list[dict[str, Any]] = []

    for rmeta_path in metas:
        rmeta = json.loads(rmeta_path.read_text(encoding="utf-8"))
        if rmeta.get("split") != split or rmeta.get("status") != "complete":
            continue
        cfg_id, seed, cond = str(rmeta["config_id"]), int(rmeta["seed"]), str(rmeta["condition"])
        full_key = run_key(cfg_id, seed, cond, split, smoke=include_smoke)
        full_meta_path = results_dir / f"{full_key}.meta.json"
        full_jsonl_path = results_dir / f"{full_key}.jsonl"
        rjsonl_path = rmeta_path.with_name(rmeta_path.name.replace(".meta.json", ".jsonl"))

        issues: list[str] = []
        if not full_meta_path.is_file() or not full_jsonl_path.is_file():
            issues.append("missing_reference_full_run")
            records.append({"run_key": full_key, "ok": False, "issues": issues})
            continue

        fmeta = json.loads(full_meta_path.read_text(encoding="utf-8"))
        if not include_smoke:
            if (rmeta.get("synthetic_run") is not False or rmeta.get("trial_run") is not False
                    or not rmeta.get("execution_sha256") or not rmeta.get("started_at_utc")
                    or rmeta["started_at_utc"] == fmeta.get("started_at_utc")
                    or rmeta.get("resumed_rows") != 0):
                issues.append("missing_independent_execution")
            if cfg_id != "fp16" and (not rmeta.get("quant_run_id") or not rmeta.get("checkpoint_files_sha256")
                                     or rmeta.get("calibration_seed") != seed):
                issues.append("missing_checkpoint_identity")
        for k in ("prompt_hash", "data_sha256", "model_revision", "quant_run_id", "checkpoint_files_sha256"):
            if rmeta.get(k) != fmeta.get(k):
                issues.append(f"{k}_mismatch")

        if (not rjsonl_path.is_file() or file_digest(rjsonl_path) != rmeta.get("jsonl_sha256")
                or file_digest(full_jsonl_path) != fmeta.get("jsonl_sha256")):
            records.append({"run_key": full_key, "ok": False, "issues": ["reload_checksum_mismatch"]})
            continue
        r_rows = [json.loads(l) for l in rjsonl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        f_rows = {
            row["item_id"]: row
            for row in (json.loads(l) for l in full_jsonl_path.read_text(encoding="utf-8").splitlines() if l.strip())
        }
        try:
            validate_saved_rows(r_rows, list(f_rows.values()), fmeta)
            if not include_smoke and (rmeta.get("n_items") != len(r_rows)
                    or any(r.get("n_prompt_tokens") != f_rows[r["item_id"]].get("n_prompt_tokens") for r in r_rows)):
                issues.append("reload_count_or_tokens_mismatch")
        except (KeyError, ValueError):
            records.append({"run_key": full_key, "ok": False, "issues": ["invalid_reload_predictions"]})
            continue
        if len(r_rows) < min_items:
            issues.append(f"too_few_items({len(r_rows)}<{min_items})")

        max_diff = 0.0
        pred_changed = 0
        for r in r_rows:
            iid = r["item_id"]
            if iid not in f_rows:
                issues.append(f"unknown_item_id:{iid}")
                continue
            ref = f_rows[iid]
            if r["question_variant_hash"] != ref["question_variant_hash"]:
                issues.append(f"variant_hash_mismatch:{iid}")
            for lab in LABELS:
                max_diff = max(max_diff, abs(float(r[f"logp_{lab}"]) - float(ref[f"logp_{lab}"])))
            if r["pred"] != ref["pred"]:
                pred_changed += 1

        if pred_changed > 0:
            issues.append(f"pred_changed={pred_changed}")
        if max_diff > max_logp_tol:
            issues.append(f"max_abs_dlogp={max_diff:.4e}>{max_logp_tol:.4e}")

        records.append({
            "run_key": full_key,
            "config_id": cfg_id,
            "seed": seed,
            "condition": cond,
            "n_reloaded_items": len(r_rows),
            "n_passages": len({r["passage_id"] for r in r_rows}),
            "n_logp_compared": len(r_rows) * len(LABELS),
            "n_correct": sum(r["correct"] for r in r_rows),
            "max_logp_tol": max_logp_tol,
            "max_abs_dlogp": max_diff,
            "pred_changed": pred_changed,
            "quant_run_id": rmeta.get("quant_run_id"),
            "ok": len(issues) == 0,
            "issues": issues,
        })

    quant_verified = [r for r in records if r.get("ok") and r.get("config_id") != "fp16"]
    return {
        "checked": len(records),
        "quant_reload_verified_count": len(quant_verified),
        "all_ok": bool(records) and all(r["ok"] for r in records) and len(quant_verified) >= 1,
        "runs": records,
    }


def build_quality_report(
    results_dir: Path,
    parquet_path: Path,
    cfg: dict[str, Any],
    *,
    split: str = "dev",
    stage: str = "full",
    include_smoke: bool = False,
    quant_dir: Path | None = None,
    reload_dir: Path | None = None,
    min_reload_items: int = 20,
) -> dict[str, Any]:
    if split != "dev":
        raise ValueError("Week 2 quality checks run strictly on split='dev'")

    expected_by_cond = {cond: load_split(parquet_path, split, cond) for cond in CONDITIONS}
    parquet_sha = file_digest(parquet_path)
    phash = compute_prompt_hash(cfg)
    rev = cfg["model"]["revision"]
    seeds = [17] if stage == "seed17" else cfg["evaluation"]["seeds"]
    tv3_index = {k: meta for k, (_, meta) in tv3_handoffs(quant_dir, seeds).items()}

    release_verified = False
    if parquet_path.with_name("split_summary.json").is_file():
        summary = check_dataset(parquet_path, ROOT / cfg["data"]["tv2_dir"])
        release_verified = summary["tv2_version_status"] == "frozen"
    slots = expected_matrix(cfg, stage=stage)
    rows = [
        inspect_run_slot(
            results_dir,
            config_id=cid,
            seed=seed,
            condition=cond,
            split=split,
            expected_items=expected_by_cond[cond],
            parquet_sha=parquet_sha,
            expected_prompt_hash=phash,
            expected_revision=rev,
            include_smoke=include_smoke,
            tv3_index=tv3_index,
        )
        for cid, seed, cond in slots
    ]
    reload_rep = verify_reload_runs(
        results_dir, reload_dir,
        split=split, include_smoke=include_smoke, min_items=min_reload_items,
    )
    if reload_dir and not include_smoke and stage == "full" and tv3_index:
        audit_path = reload_dir / "checkpoint_audit.json"
        receipt = reload_dir / "import.json"
        if audit_path.is_file() or receipt.is_file():
            audit = json.loads(audit_path.read_bytes()) if audit_path.is_file() else {}
            expected = {m["run_id"]: m["checkpoint_files_sha256"] for m in tv3_index.values()}
            matches = {k for k, v in audit.items() if k in expected and v == expected[k]}
            ok = len(matches) == len(audit) and all(
                r.get("quant_run_id") in matches for r in reload_rep["runs"] if r.get("config_id") != "fp16")
            if receipt.is_file():
                evidence = json.loads(receipt.read_bytes())
                names = {"checkpoint_audit.json"} | {
                    r["run_key"] + ext for r in reload_rep["runs"] for ext in (".jsonl", ".csv", ".meta.json")
                }
                ok = ok and all((reload_dir / name).is_file() and
                                file_digest(reload_dir / name) == evidence["files_sha256"].get(name) for name in names)
            reload_rep["checkpoint_audit"] = dict(ok=ok, matched=len(matches),
                                                  files=sum(len(audit[k]) for k in matches))
            reload_rep["all_ok"] = reload_rep["all_ok"] and ok

    for row in rows:
        key = (row["config_id"], row["seed"])
        if (quant_dir is not None and not include_smoke and row["present"]
                and key[0] != "fp16" and key not in tv3_index):
            row["valid"] = row["quant_handoff_ok"] = False
            row["issues"].append("missing_tv3_metadata")
    n_valid = sum(1 for r in rows if r["valid"])
    n_present = sum(1 for r in rows if r["present"])
    quant_ids = {
        (r["config_id"], r["seed"]): r["quant_run_id"]
        for r in rows
        if r["config_id"] != "fp16" and r["quant_run_id"]
    }
    return {
        "schema_version": 1,
        "stage": stage,
        "split": split,
        "synthetic_run": bool(include_smoke),
        "parquet_sha256": parquet_sha,
        "frozen_release_verified": release_verified,
        "prompt_hash": phash,
        "model_revision": rev,
        "expected_runs": len(rows),
        "present_runs": n_present,
        "valid_runs": n_valid,
        "all_runs_valid": n_valid == len(rows),
        "distinct_quant_checkpoints": len(set(quant_ids.values())),
        "matched_tv3_manifests": sum(key in tv3_index and tv3_index[key]["run_id"] == run_id
                                     for key, run_id in quant_ids.items()),
        "reload_verification": reload_rep,
        "rows": rows,
    }


def evaluate_day14_gate(
    quality_report: dict[str, Any],
    *,
    cfg: dict[str, Any],
    tv2_dir: Path,
    results_dir: Path,
    label_check_csv: Path,
    adjudication_md: Path,
) -> dict[str, Any]:
    """Programmatic checklist for the Day-14 gate before unlocking test in Week 3."""
    version = json.loads((tv2_dir / "version.json").read_text(encoding="utf-8"))
    sem_review = review_status(tv2_dir)

    adj_path = tv2_dir / "adjudication.json"
    act_path = tv2_dir / "active_manifest.jsonl"
    lstat: dict[str, Any] | None = None
    if adj_path.is_file() and act_path.is_file() and label_check_csv.is_file():
        raw_src, _ = load_source(tv2_dir)
        decisions = json.loads(adj_path.read_text(encoding="utf-8"))
        active_ids = {r["question_id"] for r in read_jsonl(act_path)}
        cand_stat = label_status(raw_src, label_check_csv, decisions, active_ids)
        if cand_stat["sample_valid"]:
            expected_sha = version.get("label_records_sha256")
            checksum_ok = bool(expected_sha and cand_stat["records_sha256"] == expected_sha)
            cand_stat["checksum_ok"] = checksum_ok
            cand_stat["accepted"] = bool(cand_stat["accepted"] and checksum_ok)
            lstat = cand_stat

    if lstat is not None:
        gate2_ok = bool(lstat["accepted"] and adjudication_md.is_file())
        gate2_detail = (
            f"reviewed={lstat['reviewed']}/20, excluded={lstat['excluded_items']}, "
            f"unresolved={lstat['unresolved_items']}, checksum_ok={lstat['checksum_ok']}, doc={adjudication_md.is_file()}"
        )
    else:
        gate2_ok = False
        gate2_detail = "Missing or invalid reviewed label sample"

    scan_dirs = [results_dir]
    legacy_dir = ROOT / "eval" / "results" / "per_item"
    if results_dir.resolve() == (ROOT / cfg["paths"]["per_item"]).resolve() and legacy_dir.exists():
        scan_dirs.append(legacy_dir)
    any_test_outputs = any(
        "__test" in p.name and "__smoke." not in p.name
        for d in scan_dirs
        if d.exists()
        for p in d.glob("*__test*") if p.is_file()
    )

    frozen = version.get("status") == "frozen" and bool(sem_review.get("review_complete"))
    if frozen:
        frozen = check_integrity(tv2_dir)["all_ok"] and quality_report["frozen_release_verified"]
    gates = [
        {
            "gate": "1_tv2_data_frozen_and_reviewed",
            "ok": frozen,
            "detail": f"tv2_status={version.get('status')}, unresolved_pairs={sem_review.get('unresolved_pairs')}",
        },
        {
            "gate": "2_label_check_20_adjudicated",
            "ok": gate2_ok,
            "detail": gate2_detail,
        },
        {
            "gate": "3_all_30_dev_runs_valid",
            "ok": (
                not quality_report["synthetic_run"]
                and quality_report["stage"] == "full"
                and quality_report["expected_runs"] == 30
                and quality_report["all_runs_valid"]
            ),
            "detail": f"valid={quality_report['valid_runs']}/{quality_report['expected_runs']} (synthetic={quality_report['synthetic_run']})",
        },
        {
            "gate": "4_nine_distinct_awq_checkpoints",
            "ok": not quality_report["synthetic_run"] and quality_report["distinct_quant_checkpoints"] == 9
                  and quality_report["matched_tv3_manifests"] == 9,
            "detail": f"distinct_quant_run_ids={quality_report['distinct_quant_checkpoints']}/9, manifests={quality_report['matched_tv3_manifests']}/9",
        },
        {
            "gate": "5_partial_reload_reproducibility",
            "ok": not quality_report["synthetic_run"] and bool(quality_report["reload_verification"]["all_ok"]),
            "detail": f"quant_reload_verified={quality_report['reload_verification'].get('quant_reload_verified_count', 0)}",
        },
        {
            "gate": "6_test_split_untouched_before_freeze",
            "ok": cfg["evaluation"].get("allow_test_eval") is False and cfg["evaluation"]["active_split"] == "dev"
                  and version.get("test_evaluation") == "locked" and not any_test_outputs,
            "detail": f"active_split={cfg['evaluation']['active_split']}, TV2={version.get('test_evaluation')}, "
                      f"allow_test_eval={cfg['evaluation'].get('allow_test_eval')}, test_outputs_present={any_test_outputs}",
        },
    ]

    return {
        "gate_passed": all(g["ok"] for g in gates),
        "requires_team_approval": True,
        "reload_verification": quality_report["reload_verification"],
        "gates": gates,
        "frozen_protocol_spec": {
            "protocol_version": cfg["protocol_version"],
            "model_id": cfg["model"]["model_id"],
            "model_revision": cfg["model"]["revision"],
            "prompt_hash": quality_report["prompt_hash"],
            "parquet_sha256": quality_report["parquet_sha256"],
            "tv2_test_jsonl_sha256": file_digest(tv2_dir / "test.jsonl"),
            "tv2_test_manifest_sha256": file_digest(tv2_dir / "test_manifest.jsonl"),
            "tv2_active_manifest_sha256": file_digest(act_path) if act_path.is_file() else None,
            "tv2_version_sha256": file_digest(tv2_dir / "version.json"),
            "active_counts": version["active_counts"],
            "fp16_reference_seed": cfg["evaluation"]["fp16_reference_seed"],
            "benchmark": cfg["benchmark"],
            "prompt_version": cfg["prompt"]["prompt_version"],
            "scoring": cfg["scoring"],
            "manifest_refs_sha256": file_digest(tv2_dir / "week2_manifest_refs.json"),
            "tie_break": "first maximum in A, B, C, D order",
            "invalid_scores_or_truncation": "reject run",
            "pairing": "clean and noisy on each error's active IDs, common IDs for cross-error comparisons",
            "primary": "G = equal mean over errors and seeds of A_S_noisy - A_R_noisy",
            "secondary": ["mean gold margin drop", "Spearman(TIR, margin drop)", "D_C-D_F", "D_C-D_R", "B_T=D_R-D_S"],
            "bootstrap": {"method": "paired_cluster_bootstrap_by_passage_id", "n_boot": N_BOOT, "seed": BOOT_SEED},
            "behavioral": "Separate INV/DIR, F and C/R/S seed 17, excluded from G",
            "figures": ["accuracy", "paired contrasts and G with 95% CI", "resource costs"],
            "config_ids": cfg["evaluation"]["config_ids"],
            "seeds": cfg["evaluation"]["seeds"],
            "conditions": cfg["evaluation"]["conditions"],
        },
    }


def render_quality_markdown(rep: dict[str, Any]) -> str:
    lines = [f"# Bảng kiểm chất lượng lượt chạy Tuần 2 (`{rep['split'].upper()}`, stage=`{rep['stage']}`)\n\n"]
    if rep["synthetic_run"]:
        lines.append("> **SMOKE TEST (`synthetic_run=true`)**: Dữ liệu kiểm thử logic CPU, không phải kết quả checkpoint thật.\n\n")
    lines.extend([
        f"- **Model revision**: `{rep['model_revision']}` | `prompt_hash`: `{rep['prompt_hash']}`\n",
        f"- **Parquet SHA-256 hiện tại**: `{rep['parquet_sha256']}`\n",
        f"- **Tổng hợp lượt chạy**: có mặt `{rep['present_runs']}/{rep['expected_runs']}`, "
        f"**hợp lệ hoàn toàn `{rep['valid_runs']}/{rep['expected_runs']}`** "
        f"(`all_runs_valid={rep['all_runs_valid']}`)\n",
        f"- **Số checkpoint AWQ phân biệt (`quant_run_id`)**: `{rep['distinct_quant_checkpoints']}`\n\n",
        "## 1. Ma trận kiểm tra từng lượt chạy\n\n",
        "| Cấu hình | Seed | Điều kiện | Số câu | Accuracy | Parquet SHA | Checksum | ID/Hash/Logp | Handoff TV3 | Trạng thái / Lỗi |\n",
        "| --- | ---: | --- | ---: | ---: | --- | --- | --- | --- | --- |\n",
    ])
    for r in rep["rows"]:
        acc = f"{r['accuracy']*100:.2f}%" if r["accuracy"] is not None else "-"
        cnt = f"{r['n_items']}/{r['expected_items']}"
        status = "PASS" if r["valid"] else (", ".join(r["issues"]) or "FAIL")
        lines.append(
            f"| `{r['config_id']}` | {r['seed']} | `{r['condition']}` | {cnt} | {acc} | "
            f"{'ok' if r['parquet_sha_ok'] else 'LỆCH'} | {'ok' if r['checksum_ok'] else 'LỆCH'} | "
            f"{'ok' if r['ids_and_hashes_ok'] else 'LỆCH'} | {'ok' if r['quant_handoff_ok'] else 'CHỜ'} | {status} |\n"
        )

    rel = rep["reload_verification"]
    lines.append("\n## 2. Kiểm chứng chạy lại một phần trên checkpoint đã tải lại (Reload Reproducibility)\n\n")
    if not rel["runs"]:
        lines.append("Chưa có kết quả chấm lại độc lập trong `eval/results/reload_check/`. "
                     "Dùng [notebook TV4](../notebooks/tv4_week2_reload.ipynb) với checkpoint S17 gốc.\n")
    else:
        lines.append("| Lượt đối chiếu | Số câu chạy lại | `max \\|Δ logp\\|` | Số câu đổi nhãn | `quant_run_id` | Kết quả |\n")
        lines.append("| --- | ---: | ---: | ---: | --- | --- |\n")
        for rr in rel["runs"]:
            qshort = (rr.get("quant_run_id") or "-")[:12]
            verdict = "PASS" if rr["ok"] else ", ".join(rr["issues"])
            lines.append(
                f"| `{rr['run_key']}` | {rr.get('n_reloaded_items', 0)} | `{rr.get('max_abs_dlogp', 0.0):.3e}` | "
                f"{rr.get('pred_changed', 0)} | `{qshort}` | {verdict} |\n"
            )
    return "".join(lines)


def render_day14_markdown(gate_rep: dict[str, Any]) -> str:
    spec = gate_rep["frozen_protocol_spec"]
    passed = sum(g["ok"] for g in gate_rep["gates"])
    labels = [
        "Dữ liệu TV2 đã khóa, hết cặp chờ phân xử",
        "Đã rà 20 nhãn và xử lý câu mơ hồ",
        "Đủ 30 lượt dev hợp lệ",
        "Chín checkpoint khớp manifest",
        "Đã đối chiếu lượt nạp lại độc lập",
        "Tập test vẫn khóa, chưa thấy dự đoán test",
    ]
    lines = [
        "# Biên bản kỹ thuật ngày 14\n\n",
        f"**Đạt {passed}/{len(labels)} kiểm tra kỹ thuật.** ",
        "Có thể chuẩn bị tuần 3. " if gate_rep["gate_passed"] else "Cần xử lý mục còn thiếu. ",
        "Việc chấm test cần [quyết định của nhóm](day14_team_decision.md).\n\n",
        "## 1. Kiểm tra trước test\n\n",
        "| Hạng mục | Kết quả | Bằng chứng |\n|---|---|---|\n",
    ]
    for label, g in zip(labels, gate_rep["gates"], strict=True):
        lines.append(f"| {label} | {'Đạt' if g['ok'] else 'Chưa đạt'} | {g['detail']} |\n")
    reload = gate_rep["reload_verification"]
    for r in reload["runs"]:
        if r.get("ok"):
            lines.append(f"\nLượt `{r['run_key']}` gồm {r['n_reloaded_items']} câu từ {r['n_passages']} đoạn. "
                         f"Có {r['pred_changed']} đáp án thay đổi. Sai lệch tuyệt đối lớn nhất của "
                         f"{r['n_logp_compared']} điểm log-xác suất bằng {r['max_abs_dlogp']:.6g} "
                         f"với ngưỡng {r['max_logp_tol']:.2f}.\n")
    audit = reload.get("checkpoint_audit")
    if audit:
        lines.append(f"\nBảng SHA-256 từ Kaggle khớp {audit['files']} tệp thuộc {audit['matched']} checkpoint. "
                     f"Kiểm tra toàn vẹn bằng chứng {'đạt' if audit['ok'] else 'không đạt'}.\n")
    lines.extend([
        "\n## 2. Cấu hình và mẫu số\n\n",
        f"- Mô hình `{spec['model_id']}@{spec['model_revision']}`\n",
        f"- Prompt `{spec['prompt_version']}` · SHA-256 `{spec['prompt_hash']}`\n",
        f"- Parquet · SHA-256 `{spec['parquet_sha256']}`\n",
        f"- ID và quy tắc loại · SHA-256 `{spec['tv2_active_manifest_sha256']}`\n",
        f"- F dùng chung seed {spec['fp16_reference_seed']}. C, R và S dùng các seed `{spec['seeds']}`.\n",
        f"- Bootstrap ghép cặp theo đoạn văn với B = {spec['bootstrap']['n_boot']}, "
        f"seed {spec['bootstrap']['seed']}, CI 95% theo phân vị.\n\n",
        "| Tập | Chuẩn | Mất dấu | Đảo ký tự | Dự đoán trên 10 mô hình |\n|---|---:|---:|---:|---:|\n",
    ])
    for split, counts in spec["active_counts"].items():
        lines.append(f"| {split} | {counts['clean']} | {counts['strip_diacritics']} | {counts['swap_adjacent']} "
                     f"| {10*sum(counts.values())} |\n")
    lines.extend([
        "\nSố dự đoán test là dự toán. [Bản cấu hình chi tiết](../results/diagnostics/day14_gate.json) "
        "lưu thêm mã kiểm tra tệp test, manifest và thông số benchmark.\n",
        "\n## 3. Quy tắc chấm và tổng hợp\n\n",
        "Chấm từng nhãn A–D ngay sau prompt bằng log-xác suất FP32. Khi hòa, chọn nhãn đầu tiên theo thứ tự A–D. "
        "Loại lượt có điểm không hữu hạn hoặc có prompt bị cắt.\n\n",
        "Ghép câu chuẩn với từng lỗi trên ID còn hiệu lực của lỗi đó. Dùng giao ba điều kiện khi so chéo lỗi. "
        "G là trung bình đều của S trừ R trên hai lỗi và ba seed. Mỗi lần bootstrap rút lại đoạn văn, "
        "giữ nguyên các câu cùng đoạn, các cấu hình và seed, rồi tính lại mẫu số cho từng lỗi. "
        "Tách bộ INV/DIR khỏi G.\n\n",
        "Ba biểu đồ trình bày [độ chính xác theo điều kiện, chênh lệch kèm CI và chi phí GPU](../../docs/tv4_week2.md). "
        "Kiểm tra tự động xác nhận dữ liệu đã phân xử. Hai phiếu dùng chung nguồn đánh giá. [Quyết định ngày 14](day14_team_decision.md) ghi phạm vi sử dụng kết quả.\n",
    ])
    return "".join(lines)


def write_quality_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "run_key", "config_id", "seed", "condition", "split", "present", "status", "valid",
        "n_items", "expected_items", "accuracy", "n_truncated",
        "parquet_sha_ok", "checksum_ok", "ids_and_hashes_ok", "quant_handoff_ok",
        "quant_run_id", "peak_vram_mb", "elapsed_s", "issues",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for r in rows:
            out = {k: r.get(k) for k in fields}
            out["issues"] = ";".join(r.get("issues", []))
            writer.writerow(out)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    ap = argparse.ArgumentParser(description="Generate Week 2 run-quality table, reload audit, and Day-14 gate report.")
    ap.add_argument("--config", default=str(ROOT / "eval" / "config" / "eval.yaml"))
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--results-dir", default=None)
    ap.add_argument("--reload-dir", default=str(ROOT / "eval" / "results" / "reload_check"))
    ap.add_argument("--quant-dir", default=None, help="Optional TV3 batch output directory containing progress_manifest.json")
    ap.add_argument("--tv2-dir", default=str(ROOT / "data" / "tv2"))
    ap.add_argument("--stage", default="full", choices=["seed17", "full"])
    ap.add_argument("--min-reload-items", type=int, default=20)
    ap.add_argument("--include-smoke", action="store_true")
    ap.add_argument("--diag-dir", default=str(ROOT / "eval" / "results" / "diagnostics"))
    ap.add_argument("--qa-dir", default=None)
    ap.add_argument("--strict-exit", action="store_true", help="Exit non-zero unless all expected runs in stage are valid")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    res_dir = Path(args.results_dir or ROOT / cfg["paths"]["per_item"])
    pq_path = Path(args.dataset or ROOT / cfg["data"]["parquet"])
    qa_dir = Path(args.qa_dir or ROOT / cfg["paths"]["qa"])
    diag_dir = Path(args.diag_dir)
    qa_dir.mkdir(parents=True, exist_ok=True)
    diag_dir.mkdir(parents=True, exist_ok=True)

    quant_dir = Path(args.quant_dir) if args.quant_dir else None
    if not args.results_dir and not args.include_smoke and quant_dir is None and (res_dir.parent / "quant").is_dir():
        quant_dir = res_dir.parent
    rep = build_quality_report(
        res_dir, pq_path, cfg,
        split="dev",
        stage=args.stage,
        include_smoke=args.include_smoke,
        quant_dir=quant_dir,
        reload_dir=Path(args.reload_dir) if args.reload_dir else None,
        min_reload_items=args.min_reload_items,
    )
    gate = evaluate_day14_gate(
        rep,
        cfg=cfg,
        tv2_dir=Path(args.tv2_dir),
        results_dir=res_dir,
        label_check_csv=qa_dir / "label_check_20.csv",
        adjudication_md=qa_dir / "label_adjudication.md",
    )

    suffix = "__smoke" if args.include_smoke else ""
    write_json(diag_dir / f"week2_run_quality__{args.stage}{suffix}.json", rep)
    write_quality_csv(diag_dir / f"week2_run_quality__{args.stage}{suffix}.csv", rep["rows"])
    write_json(diag_dir / f"reload_verification{suffix}.json", rep["reload_verification"])
    write_json(diag_dir / f"day14_gate{suffix}.json", gate)

    if not args.include_smoke:
        (qa_dir / "week2_run_quality.md").write_text(render_quality_markdown(rep), encoding="utf-8", newline="\n")
        (qa_dir / "day14_protocol_freeze.md").write_text(render_day14_markdown(gate), encoding="utf-8", newline="\n")

    summary = {
        "stage": args.stage,
        "present_runs": rep["present_runs"],
        "valid_runs": rep["valid_runs"],
        "expected_runs": rep["expected_runs"],
        "reload_all_ok": rep["reload_verification"]["all_ok"],
        "day14_gate_passed": gate["gate_passed"],
    }
    print(json.dumps(summary, ensure_ascii=False))
    if args.strict_exit and not rep["all_runs_valid"]:
        raise SystemExit(1)
    return {"quality": rep, "day14_gate": gate}


if __name__ == "__main__":
    main()
