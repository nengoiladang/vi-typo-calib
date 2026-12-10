"""CPU-only evidence inventory for PLAN.md. Missing evidence is never interpreted as a pass."""

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vi_typo_calib.data import file_digest, read_jsonl, validate_candidates, write_json
from vi_typo_calib.review import review_status
from eval.src.tv2_integrity import check


def audit(run_root):
    run_root = Path(run_root)
    tv2 = ROOT / "data/tv2"
    source = check(tv2)
    rows = read_jsonl(tv2 / "candidates.jsonl")
    validate_candidates(rows, set(json.loads((tv2 / "exclude_documents.json").read_text(encoding="utf-8"))))
    review = review_status(tv2)
    with (ROOT / "eval/qa/label_check_20.csv").open(encoding="utf-8-sig", newline="") as stream:
        labels = list(csv.DictReader(stream))
    flagged = [r["item_id"] for r in labels if r["kết luận người kiểm (đúng/sai)"].strip().lower() == "sai"]
    label_review = {"rows": len(labels), "reviewed": sum(bool(r["kết luận người kiểm (đúng/sai)"].strip()) for r in labels),
                    "flagged_items": flagged, "accepted": len(labels) == 20 and all(r["kết luận người kiểm (đúng/sai)"].strip().lower() == "đúng" for r in labels)}
    evidence = {}
    errors = {}
    def verify(name, path, action):
        if not path.exists():
            evidence[name] = False
            errors[name] = f"Missing: {path}"
            return
        try:
            action()
            evidence[name] = True
        except (ValueError, OSError, KeyError, AssertionError) as exc:
            evidence[name] = False
            errors[name] = str(exc)

    def scores(stage, count):
        from vi_typo_calib.scoring import load_score_run
        meta, scored = load_score_run(run_root / "scoring" / stage)
        assert not meta["synthetic_run"] and len(scored) == count
        cfg = json.loads((ROOT / "configs/tv1_week1.json").read_text())
        assert meta["model"]["revision"] == cfg["model_revision"]
        expected = read_jsonl(tv2 / ("pilot20.jsonl" if stage == "pilot20" else "candidates.jsonl"))
        assert {r["id"] for r in scored} == {r["id"] for r in expected}
        assert all(len(r["target_ids"]) == 64 for r in scored)
    for stage, count in (("pilot20", 20), ("full", 1000)):
        verify(stage, run_root / "scoring" / stage, lambda stage=stage, count=count: scores(stage, count))
    def selections():
        from quant.batch_runner import discover_manifests, validate_jobs
        from quant.manifest_adapter import load_quant_config
        cfg = load_quant_config()
        validate_jobs(discover_manifests(run_root / "selections", cfg["methods"], cfg["seeds"]), cfg, False)
        from vi_typo_calib.scoring import load_score_run
        from vi_typo_calib.selection import build_manifests
        meta, scored = load_score_run(run_root / "scoring/full")
        expected = build_manifests(scored, meta, token_budget=65536, seeds=cfg["seeds"], top_fraction=.25)
        for manifest in expected:
            path = run_root / "selections" / f"{manifest['method']}.seed-{manifest['seed']}.json"
            assert json.loads(path.read_text()) == manifest, "Selection differs from scored candidates"
    verify("selections", run_root / "selections", selections)
    def checkpoint():
        from quant.checkpoint import validate_handoff
        from quant.manifest_adapter import load_quant_config, load_and_validate_manifest
        cfg = load_quant_config()
        handoff = validate_handoff(run_root / "quant_trial/checkpoint", cfg["model_id"], cfg["model_revision"])
        trial, _ = load_and_validate_manifest(run_root / "trial_manifest.json", cfg, allow_trial=True)
        parent, _ = load_and_validate_manifest(run_root / "selections/mixed_sensitive.seed-17.json", cfg)
        assert trial["trial_source"] == "tv1_selection" and trial["parent_manifest_sha256"] == parent["manifest_sha256"]
        assert handoff["trial_run"] and handoff["seed"] == 17
        assert 8 <= len(trial["entries"]) <= 16
        meta = json.loads((run_root / "quant_trial/run_meta.json").read_text())
        assert meta["manifest_sha256"] == trial["manifest_sha256"]
        assert all(e in parent["entries"] for e in trial["entries"])
    verify("quant_trial_reload", run_root / "quant_trial/run_meta.json", checkpoint)
    def evaluation():
        from eval.src.qa_checks import run
        from eval.src.prompt import load_config
        rep = run(run_root / "eval/per_item", run_root / "eval/data/belebele_vie.parquet", load_config(), "dev")
        assert rep["ok"], "Per-item QA failed"
        expected = {(c, v) for c in ("fp16", "mixed_sensitive") for v in ("clean", "strip_diacritics", "swap_adjacent")}
        assert {(r["config_id"], r["condition"]) for r in rep["runs"]} == expected
        quant_meta = json.loads((run_root / "quant_trial/run_meta.json").read_text())
        for p in (run_root / "eval/per_item").glob("mixed_sensitive*.meta.json"):
            m = json.loads(p.read_text())
            assert m["trial_run"] and not m["synthetic_run"]
            assert m["execution_sha256"] and m.get("quant_run_id") == quant_meta["run_id"]
    verify("dev_evaluation", run_root / "eval/per_item", evaluation)
    def budget():
        report = json.loads((run_root / "gpu_estimate.json").read_text())
        assert report["estimate_complete"] and report["reserve_fraction"] == .25
        assert report["n_quant_runs"] == 9
    verify("gpu_budget", run_root / "gpu_estimate.json", budget)
    verify("environment", run_root / "environment_kaggle.txt",
           lambda: (run_root / "environment_kaggle.txt").read_text(encoding="utf-8"))
    frozen = json.loads((tv2 / "version.json").read_text())["status"] == "frozen"
    data_ok = source["all_ok"] and len(rows) == 1000
    return {"data_integrity_ok": data_ok, "candidate_count": len(rows), "data_status": source["status"],
            "semantic_review": review, "label_review": label_review, "gpu_evidence": evidence, "missing_or_invalid": errors,
            "end_to_end_evidence_complete": data_ok and all(evidence.values()),
            "week1_complete": data_ok and all(evidence.values()) and review["review_complete"] and label_review["accepted"] and frozen,
            "test_evaluation": "locked", "note": "GPU runs must be executed on Kaggle. Dev results remain provisional until review/adjudication and data freeze."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", default="outputs/week1")
    parser.add_argument("--output", default="outputs/week1_audit.json")
    args = parser.parse_args()
    report = audit(args.run_root)
    write_json(args.output, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
