"""Week 2 run-quality matrix, checkpoint reload reproducibility check, and Day-14 protocol freeze gate."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.src.data_belebele import CONDITIONS, label_status, load_source, load_split  # noqa: E402
from eval.src.prompt import LABELS, compute_prompt_hash, load_config  # noqa: E402
from eval.src.run_eval import run_key  # noqa: E402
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


def _load_tv3_quant_index(quant_dir: Path | None) -> dict[tuple[str, int], dict[str, Any]]:
    if quant_dir is None or not quant_dir.exists():
        return {}
    index: dict[tuple[str, int], dict[str, Any]] = {}
    prog_path = quant_dir / "progress_manifest.json"
    if prog_path.is_file():
        prog = json.loads(prog_path.read_text(encoding="utf-8"))
        for entry in prog.get("runs", []):
            mpath = Path(entry.get("meta_path", ""))
            if not mpath.is_file() and entry.get("run_name"):
                cand = quant_dir / entry["run_name"] / "run_meta.json"
                if cand.is_file():
                    mpath = cand
            if mpath.is_file():
                meta = json.loads(mpath.read_text(encoding="utf-8"))
                index[(str(meta["method"]), int(meta["seed"]))] = meta
    else:
        for mpath in sorted(quant_dir.glob("*/run_meta.json")):
            meta = json.loads(mpath.read_text(encoding="utf-8"))
            if "method" in meta and "seed" in meta:
                index[(str(meta["method"]), int(meta["seed"]))] = meta
    return index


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
            q_ok = bool(meta.get("quant_run_id")) and meta.get("calibration_seed") == seed
            if (config_id, seed) in tv3_index:
                tv3_meta = tv3_index[(config_id, seed)]
                reload_ok = bool((tv3_meta.get("reload_verification") or {}).get("reload_verified"))
                q_ok = (
                    q_ok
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
        if rows:
            df = pd.DataFrame(rows)
            exp_map = {it["item_id"]: it for it in expected_items}
            ids_ok = (
                len(df) == len(expected_items)
                and df["item_id"].is_unique
                and set(df["item_id"]) == set(exp_map)
            )
            row_ok = ids_ok
            n_trunc = 0
            if ids_ok:
                for r in df.itertuples():
                    ref = exp_map[r.item_id]
                    lps = [getattr(r, f"logp_{lab}") for lab in LABELS]
                    if any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in lps):
                        row_ok = False
                        break
                    argmax = LABELS[max(range(4), key=lambda idx: lps[idx])]
                    if (
                        r.passage_id != ref["passage_id"]
                        or r.answer != ref["answer"]
                        or r.question_variant_hash != ref["question_variant_hash"]
                        or r.prompt_hash != expected_prompt_hash
                        or r.pred != argmax
                        or bool(r.correct) != (r.pred == r.answer)
                    ):
                        row_ok = False
                        break
                    if r.truncated:
                        n_trunc += 1
            base["n_truncated"] = n_trunc
            if n_trunc > 0:
                issues.append(f"truncated={n_trunc}")
            base["ids_and_hashes_ok"] = bool(row_ok and n_trunc == 0)
            if not row_ok:
                issues.append("item_or_prediction_integrity_failed")
            base["accuracy"] = float(df["correct"].mean()) if "correct" in df.columns else None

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
        for k in ("prompt_hash", "data_sha256", "model_revision", "quant_run_id", "checkpoint_files_sha256"):
            if rmeta.get(k) != fmeta.get(k):
                issues.append(f"{k}_mismatch")

        r_rows = [json.loads(l) for l in rjsonl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        f_rows = {
            row["item_id"]: row
            for row in (json.loads(l) for l in full_jsonl_path.read_text(encoding="utf-8").splitlines() if l.strip())
        }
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
    tv3_index = _load_tv3_quant_index(quant_dir)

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
        "prompt_hash": phash,
        "model_revision": rev,
        "expected_runs": len(rows),
        "present_runs": n_present,
        "valid_runs": n_valid,
        "all_runs_valid": n_valid == len(rows),
        "distinct_quant_checkpoints": len(set(quant_ids.values())),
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
            is_canon = label_check_csv.resolve() == (ROOT / "eval" / "qa" / "label_check_20.csv").resolve()
            checksum_ok = (not is_canon) or (not expected_sha) or (cand_stat["records_sha256"] == expected_sha)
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
        with label_check_csv.open(encoding="utf-8-sig", newline="") as f:
            labels = list(csv.DictReader(f))
        verdicts = [r["kết luận người kiểm (đúng/sai)"].strip().lower() for r in labels]
        reviewed_n = sum(v in ("đúng", "sai") for v in verdicts)
        flagged = [r["item_id"] for r, v in zip(labels, verdicts) if v == "sai"]
        notes_filled = all(
            bool((r.get("ghi chú") or "").strip())
            for r, v in zip(labels, verdicts)
            if v == "sai"
        )
        gate2_ok = len(labels) == 20 and reviewed_n == 20 and (len(flagged) == 0 or (notes_filled and adjudication_md.is_file()))
        gate2_detail = f"reviewed={reviewed_n}/20, flagged={flagged}, notes_filled={notes_filled}, doc={adjudication_md.is_file()}"

    scan_dirs = [results_dir]
    legacy_dir = ROOT / "eval" / "results" / "per_item"
    if results_dir.resolve() == (ROOT / cfg["paths"]["per_item"]).resolve() and legacy_dir.exists():
        scan_dirs.append(legacy_dir)
    any_test_outputs = any(
        "__test" in p.name and not p.name.endswith("__smoke.meta.json")
        for d in scan_dirs
        if d.exists()
        for p in d.glob("*.meta.json")
    )

    gates = [
        {
            "gate": "1_tv2_data_frozen_and_reviewed",
            "ok": version.get("status") == "frozen" and bool(sem_review.get("review_complete")),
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
            "ok": not quality_report["synthetic_run"] and quality_report["distinct_quant_checkpoints"] == 9,
            "detail": f"distinct_quant_run_ids={quality_report['distinct_quant_checkpoints']}/9",
        },
        {
            "gate": "5_partial_reload_reproducibility",
            "ok": not quality_report["synthetic_run"] and bool(quality_report["reload_verification"]["all_ok"]),
            "detail": f"quant_reload_verified={quality_report['reload_verification'].get('quant_reload_verified_count', 0)}",
        },
        {
            "gate": "6_test_split_untouched_before_freeze",
            "ok": cfg["evaluation"].get("allow_test_eval") is False and not any_test_outputs,
            "detail": f"allow_test_eval={cfg['evaluation'].get('allow_test_eval')}, test_outputs_present={any_test_outputs}",
        },
    ]

    return {
        "gate_passed": all(g["ok"] for g in gates),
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
            "bootstrap": {"method": "paired_cluster_bootstrap_by_passage_id", "n_boot": 10000, "seed": 2026},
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
        lines.append("_Chưa có lượt chạy kiểm chứng reload trong `eval/results/reload_check/` (chờ checkpoint 4-bit của TV3)._\n")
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
    status_banner = "**ĐẠT — ĐỦ ĐIỀU KIỆN ĐÓNG BĂNG ĐỂ SANG TUẦN 3**" if gate_rep["gate_passed"] else "**CHƯA ĐẠT — GIỮ KHÓA TẬP TEST (`allow_test_eval: false`)**"
    lines = [
        "# Biên bản kiểm tra Cổng Ngày 14 (Protocol Freeze trước khi mở `test`)\n\n",
        f"- **Trạng thái cổng ngày 14**: {status_banner}\n\n",
        "## 1. Bảng kiểm 6 điều kiện bắt buộc\n\n",
        "| Hạng mục cổng ngày 14 | Đạt? | Chi tiết thực tế |\n",
        "| --- | --- | --- |\n",
    ]
    for g in gate_rep["gates"]:
        lines.append(f"| `{g['gate']}` | {'ĐẠT' if g['ok'] else 'CHƯA'} | {g['detail']} |\n")

    lines.extend([
        "\n## 2. Thông số Protocol khóa cố định cho lần chạy `test` ở Tuần 3\n\n",
        f"- **Model & Revision**: `{spec['model_id']}@{spec['model_revision']}`\n",
        f"- **Prompt hash cố định**: `{spec['prompt_hash']}`\n",
        f"- **Parquet dữ liệu chuẩn hóa SHA-256**: `{spec['parquet_sha256']}`\n",
        f"- **Nguồn `data/tv2/test.jsonl` SHA-256**: `{spec['tv2_test_jsonl_sha256']}`\n",
        f"- **Nguồn `data/tv2/test_manifest.jsonl` SHA-256**: `{spec['tv2_test_manifest_sha256']}`\n",
        f"- **Cấu hình đánh giá**: `{spec['config_ids']}` × seeds `{spec['seeds']}` × điều kiện `{spec['conditions']}`\n",
        f"- **Quy trình thống kê**: `{spec['bootstrap']['method']}` (`B={spec['bootstrap']['n_boot']}`, `seed={spec['bootstrap']['seed']}`, CI 95%)\n",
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

    rep = build_quality_report(
        res_dir, pq_path, cfg,
        split="dev",
        stage=args.stage,
        include_smoke=args.include_smoke,
        quant_dir=Path(args.quant_dir) if args.quant_dir else None,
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
