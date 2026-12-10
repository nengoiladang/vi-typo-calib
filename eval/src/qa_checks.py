"""End-to-end QA for per-item results: data -> prompt -> log-prob -> per-question table.

Run:  python eval/src/qa_checks.py --split dev
Exit code 1 if any assertion fails. Smoke (toy) runs are skipped unless --include-smoke; real and synthetic
runs are never mixed.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.src.data_belebele import CONDITIONS, load_split  # noqa: E402
from eval.src.prompt import LABELS, compute_prompt_hash, load_config  # noqa: E402
from vi_typo_calib.data import file_digest, write_json  # noqa: E402

REQUIRED = ["item_id", "passage_id", "split", "config_id", "seed", "condition", "logp_A", "logp_B", "logp_C",
            "logp_D", "pred", "answer", "correct", "question_variant_hash", "prompt_hash"]


class Checker:
    def __init__(self) -> None:
        self.results: list[dict] = []

    def check(self, name: str, ok: bool, detail: str = "") -> None:
        self.results.append({"check": name, "ok": bool(ok), "detail": detail})

    @property
    def ok(self) -> bool:
        return all(r["ok"] for r in self.results)


def run(results_dir: Path, parquet: Path, cfg: dict, split: str, include_smoke: bool = False) -> dict:
    c = Checker()
    df = pd.read_parquet(parquet)
    dev_docs = set(df.loc[df["split"] == "dev", "passage_id"])
    test_docs = set(df.loc[df["split"] == "test", "passage_id"])
    c.check("passage_id không lẫn dev/test (dữ liệu)", not (dev_docs & test_docs))
    c.check("item_id duy nhất trong dữ liệu", df["item_id"].is_unique)
    this_docs, other_docs = (dev_docs, test_docs) if split == "dev" else (test_docs, dev_docs)

    metas = sorted(p for p in results_dir.glob("*.meta.json"))
    metas = [p for p in metas if include_smoke or not p.name.endswith("__smoke.meta.json")]
    runs = []
    for p in metas:
        m = json.loads(p.read_text(encoding="utf-8"))
        if m.get("status") != "complete":
            c.check(f"{p.name}: lượt đã hoàn tất", False, f"status={m.get('status')}")
            continue
        if m["split"] == split:
            runs.append((p, m))
    c.check("có ít nhất một lượt kết quả", bool(runs), f"{len(runs)} lượt trong {results_dir}")
    if not runs:
        return {"ok": False, "checks": c.results, "runs": [], "comparisons": []}
    c.check("không trộn lượt thật với lượt smoke", len({m["synthetic_run"] for _, m in runs}) == 1)
    expected_hash = compute_prompt_hash(cfg)
    expected_by_cond = {cond: load_split(parquet, split, cond) for cond in CONDITIONS}
    tables: dict[tuple, pd.DataFrame] = {}
    summaries = []
    for p, m in runs:
        key = (m["config_id"], m["seed"], m["condition"])
        tag = f"{m['config_id']}|seed={m['seed']}|{m['condition']}"
        jsonl = p.with_name(p.name.replace(".meta.json", ".jsonl"))
        csv_path = p.with_name(p.name.replace(".meta.json", ".csv"))
        c.check(f"{tag}: data checksum matches", m.get("data_sha256") == file_digest(parquet))
        c.check(f"{tag}: csv checksum matches", csv_path.exists() and file_digest(csv_path) == m.get("csv_sha256"))
        if not m["synthetic_run"]:
            c.check(f"{tag}: pinned model revision", m["model_revision"] == cfg["model"]["revision"])
        c.check(f"{tag}: unique run identity", key not in tables)
        c.check(f"{tag}: checksum jsonl khớp meta", file_digest(jsonl) == m["jsonl_sha256"])
        rows = [json.loads(l) for l in jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
        t = pd.DataFrame(rows)
        c.check(f"{tag}: đủ cột bắt buộc", all(col in t.columns for col in REQUIRED))
        if not all(col in t.columns for col in REQUIRED):
            continue
        exp = expected_by_cond[m["condition"]]
        exp_ids = [i["item_id"] for i in exp]
        c.check(f"{tag}: đủ số câu ({len(exp_ids)})", len(t) == len(exp_ids), f"có {len(t)}")
        c.check(f"{tag}: item_id không trùng", t["item_id"].is_unique)
        c.check(f"{tag}: đúng tập câu của điều kiện", set(t["item_id"]) == set(exp_ids))
        eh = {i["item_id"]: i["question_variant_hash"] for i in exp}
        eans = {i["item_id"]: i["answer"] for i in exp}
        docs = {i["item_id"]: i["passage_id"] for i in exp}
        c.check(f"{tag}: exact item to passage mapping", all(docs.get(r.item_id) == r.passage_id for r in t.itertuples()))
        for field in ("config_id", "seed", "condition", "prompt_hash"):
            c.check(f"{tag}: row {field} matches metadata", set(t[field]) == {m[field]})
        c.check(f"{tag}: question_variant_hash khớp biến thể TV2",
                all(eh.get(r.item_id) == r.question_variant_hash for r in t.itertuples()))
        c.check(f"{tag}: answer khớp dữ liệu", all(eans.get(r.item_id) == r.answer for r in t.itertuples()))
        lp = t[[f"logp_{l}" for l in LABELS]]
        c.check(f"{tag}: logp hữu hạn (không NaN/Inf)", bool(lp.map(lambda v: isinstance(v, (int, float)) and math.isfinite(v)).all().all()))
        c.check(f"{tag}: pred thuộc A-D", set(t["pred"]) <= set(LABELS))
        argmax = lp.apply(lambda r: LABELS[int(r.values.argmax())], axis=1)
        c.check(f"{tag}: pred = argmax(logp)", bool((argmax == t["pred"]).all()))
        c.check(f"{tag}: correct nhất quán", bool(((t["pred"] == t["answer"]) == t["correct"]).all()))
        c.check(f"{tag}: passage_id đúng split {split}", set(t["passage_id"]) <= this_docs and not (set(t["passage_id"]) & other_docs))
        c.check(f"{tag}: split=={split}", set(t["split"]) == {split})
        c.check(f"{tag}: prompt_hash = prompt cố định", set(t["prompt_hash"]) == {expected_hash})
        c.check(f"{tag}: không câu nào bị cắt", not bool(t["truncated"].any()), f"{int(t['truncated'].sum())} bị cắt")
        tables[key] = t.set_index("item_id")
        summaries.append({"config_id": m["config_id"], "seed": m["seed"], "condition": m["condition"], "n": len(t),
                          "accuracy": float(t["correct"].mean()), "model_revision": m["model_revision"],
                          "synthetic_run": m["synthetic_run"], "dtype": m["dtype"]})
    c.check("một prompt_hash duy nhất cho mọi lượt", len({m["prompt_hash"] for _, m in runs}) == 1)
    quant_runs = [m for _, m in runs if m["config_id"] != "fp16"]
    c.check("do not mix trial and production checkpoints", len({m.get("trial_run", False) for m in quant_runs}) <= 1)
    for cond in CONDITIONS:   # same question set across configs inside a condition
        sets = {k: frozenset(v.index) for k, v in tables.items() if k[2] == cond}
        c.check(f"điều kiện {cond}: mọi cấu hình cùng tập câu", len(set(sets.values())) <= 1)
        hashes = {k: tuple(v.loc[sorted(v.index), "question_variant_hash"]) for k, v in tables.items() if k[2] == cond}
        c.check(f"điều kiện {cond}: mọi cấu hình cùng biến thể câu hỏi", len(set(hashes.values())) <= 1)

    comparisons = []
    common = None
    for cond in CONDITIONS:
        ids = {i["item_id"] for i in expected_by_cond[cond]}
        common = ids if common is None else common & ids
    fp = {k: v for k, v in tables.items() if k[0] == "fp16"}
    for kf, tf in fp.items():
        for ko, to in tables.items():
            if ko[0] == "fp16" or ko[2] != kf[2]:
                continue
            idx = sorted(set(tf.index) & set(to.index))
            comparisons.append({
                "fp16": f"{kf[0]}|{kf[2]}", "other": f"{ko[0]}|seed={ko[1]}|{ko[2]}", "n": len(idx),
                "acc_fp16": float(tf.loc[idx, "correct"].mean()), "acc_other": float(to.loc[idx, "correct"].mean()),
                "pred_agreement": float((tf.loc[idx, "pred"] == to.loc[idx, "pred"]).mean()),
                "note": "kiểm tra đường ống, KHÔNG phải kết quả khoa học"})
    common_n = len(common or [])
    return {"ok": c.ok, "split": split, "n_runs": len(runs), "common_ids_across_conditions": common_n,
            "synthetic_run": runs[0][1]["synthetic_run"], "data_status": runs[0][1].get("split_status"),
            "checks": c.results, "runs": summaries, "comparisons": comparisons}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "eval" / "config" / "eval.yaml"))
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--results-dir", default=None)
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--include-smoke", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "eval" / "results" / "diagnostics" / "qa_checks.json"))
    args = ap.parse_args()
    cfg = load_config(args.config)
    report = run(Path(args.results_dir or ROOT / cfg["paths"]["per_item"]), Path(args.dataset or ROOT / cfg["data"]["parquet"]),
                 cfg, args.split, args.include_smoke)
    write_json(Path(args.out), report)
    failed = [r for r in report["checks"] if not r["ok"]]
    print(json.dumps({"ok": report["ok"], "n_checks": len(report["checks"]), "n_failed": len(failed),
                      "failed": failed[:10], "n_runs": report.get("n_runs", 0)}, ensure_ascii=False, indent=2))
    raise SystemExit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
