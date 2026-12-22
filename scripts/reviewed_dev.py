"""Recompute dev metrics after exclusion-only edits. Never runs inference or reads test predictions."""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.src.data_belebele import CONDITIONS, check_dataset, load_split
from eval.src.prompt import load_config
from eval.src.qa_checks import run
from vi_typo_calib.data import digest, file_digest, read_jsonl, write_json


def matching_ids(original, active, condition):
    """Check all model inputs and the reference answer, including distractors and passage."""
    before = {r["item_id"]: r for r in load_split(original, "dev", condition)}
    after = load_split(active, "dev", condition)
    fields = ["passage_id", "passage", "question", "choice_A", "choice_B", "choice_C", "choice_D", "answer"]
    for row in after:
        prev = before.get(row["item_id"])
        if not prev or any(row[k] != prev[k] for k in fields):
            raise ValueError(f"New dev inference needed for {condition}, {row['item_id']}")
    return {r["item_id"] for r in after}


def reviewed_dev(run_root, active, output=None):
    """Validate six original runs and optionally write separate, non-resumable subsets."""
    cfg = load_config()
    src = Path(run_root) / "eval"
    original = src / "data/belebele_vie.parquet"
    runs = src / "per_item"
    current = check_dataset(active, ROOT / cfg["data"]["tv2_dir"])
    qa = run(runs, original, cfg, "dev")
    expected = {(c, s, v) for c, s in (("fp16", 0), ("mixed_sensitive", 17)) for v in CONDITIONS}
    if (not qa["ok"] or qa["synthetic_run"] or qa["n_runs"] != len(expected)
            or {(r["config_id"], r["seed"], r["condition"]) for r in qa["runs"]} != expected):
        raise ValueError("Missing or invalid original Kaggle dev evidence")
    allowed = {c: matching_ids(original, active, c) for c in CONDITIONS}
    common = set.intersection(*allowed.values())
    result = {"method": "dev_subset_without_new_inference", "data_status": current["tv2_version_status"],
              "source_parquet_sha256": file_digest(original), "active_parquet_sha256": file_digest(active),
              "version_sha256": current["tv2_version_json_sha256"], "source_qa_checks": len(qa["checks"]),
              "common_ids": len(common), "conditions": {}, "source_files": {}}
    if output is not None:
        out = Path(output) / "per_item"
        if out.resolve() == runs.resolve() or out.exists() and any(out.iterdir()):
            raise FileExistsError(f"Choose a new directory for filtered results: {out}")
        out.mkdir(parents=True, exist_ok=True)
    for cond in CONDITIONS:
        stats, answers = {}, {}
        for config, seed in (("fp16", 0), ("mixed_sensitive", 17)):
            key = f"{config}__seed-{seed}__{cond}__dev"
            path = runs / f"{key}.meta.json"
            meta = json.loads(path.read_text(encoding="utf-8"))
            if (meta["config_id"], meta["seed"], meta["condition"], meta["split"]) != (config, seed, cond, "dev"):
                raise ValueError(f"Unexpected run identity: {key}")
            if not meta.get("execution_sha256") or bool(meta["trial_run"]) != (config != "fp16"):
                raise ValueError(f"Not an original week 1 inference run: {key}")
            source = {"meta_sha256": file_digest(path), "jsonl_sha256": meta["jsonl_sha256"],
                      "csv_sha256": meta["csv_sha256"], "execution_sha256": meta["execution_sha256"]}
            result["source_files"][key] = source
            rows = [r for r in read_jsonl(runs / f"{key}.jsonl") if r["item_id"] in allowed[cond]]
            correct = {r["item_id"]: int(r["correct"]) for r in rows}
            if set(correct) != allowed[cond] or len(correct) != len(rows):
                raise ValueError(f"Expected exact coverage: {key}")
            answers[config] = correct
            stats[config] = {"n": len(rows), "correct": sum(correct.values()),
                             "accuracy": sum(correct.values()) / len(rows),
                             "correct_on_common": sum(correct[k] for k in common)}
            if output is not None:
                jsonl = out / f"{key}.jsonl"
                table = out / f"{key}.csv"
                jsonl.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                 encoding="utf-8", newline="\n")
                pd.DataFrame(rows).to_csv(table, index=False, encoding="utf-8-sig", lineterminator="\n")
                subset = {k: meta[k] for k in ("protocol_version", "model_id", "model_revision", "dtype",
                          "config_id", "seed", "condition", "split", "prompt_hash", "trial_run",
                          "quant_run_id", "synthetic_run")}
                subset.update(status="complete", record_type=result["method"], source_run=source,
                              source_parquet_sha256=result["source_parquet_sha256"],
                              data_sha256=result["active_parquet_sha256"], tv2_data_status=result["data_status"],
                              split_status=current["split_status"], item_ids_sha256=digest(list(correct)),
                              n_items=len(rows), accuracy=stats[config]["accuracy"], n_truncated=0,
                              jsonl_sha256=file_digest(jsonl), csv_sha256=file_digest(table))
                write_json(out / path.name, subset)
        fp, awq = answers["fp16"], answers["mixed_sensitive"]
        stats["right_to_wrong"] = sum(fp[k] > awq[k] for k in fp)
        stats["wrong_to_right"] = sum(fp[k] < awq[k] for k in fp)
        result["conditions"][cond] = stats
    if output is not None:
        checked = run(out, active, cfg, "dev")
        if not checked["ok"] or checked["n_runs"] != 6 or checked["common_ids_across_conditions"] != len(common):
            raise ValueError("Filtered dev QA failed")
        write_json(Path(output) / "qa_checks.json", checked)
        write_json(Path(output) / "summary.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=ROOT / "outputs/week1")
    parser.add_argument("--dataset", type=Path, default=ROOT / "eval/data/belebele_vie.parquet")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/week1_reviewed")
    args = parser.parse_args()
    report = reviewed_dev(args.run_root, args.dataset, args.output)
    print(json.dumps({k: v for k, v in report.items() if k != "source_files"}, indent=2))
