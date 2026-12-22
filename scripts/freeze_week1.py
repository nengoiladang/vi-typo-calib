"""Create the Week 1 evaluation manifest from reviewed source text only. CPU, no inference."""

import argparse
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.src.data_belebele import label_status, load_source, load_tv2_dir
from vi_typo_calib.data import VARIANTS, file_digest, read_jsonl
from vi_typo_calib.review import RAW_FILES, RELEASE_FILES, REVIEW_FILES, active_manifest, review_status
from vi_typo_calib.week1 import NAMES, save, write_json
from vi_typo_calib.noise import variants


def freeze(tv2, labels, *, candidate=False):
    source, version = load_source(tv2)
    if version["status"] == "frozen":
        raise ValueError("Frozen release is read-only. Use a separate working copy for a new release.")
    decisions = json.loads((tv2 / "adjudication.json").read_text(encoding="utf-8"))
    date.fromisoformat(decisions["date"])
    review = review_status(tv2)
    if candidate and review["review_complete"]:
        raise ValueError("Omit --candidate to freeze adjudicated data")
    manifest = active_manifest(tv2, decisions, candidate=candidate)
    report = label_status(source, labels, decisions, {r["question_id"] for r in manifest})
    if not report["accepted"]:
        raise ValueError(f"Unresolved or altered manual label sample: {report}")
    for split in ("dev", "test"):
        for row in read_jsonl(tv2 / f"{split}.jsonl"):
            spans = [m.span() for m in NAMES.finditer(row["question"])]
            noisy, meta = variants(row["question"], row["question_id"], version["seed"], spans)
            # JSON represents the (start, end) tuples as arrays.
            if noisy != row["noisy_questions"] or json.loads(json.dumps(meta)) != row["noise_metadata"]:
                raise ValueError(f"Noise cannot be reproduced: {row['question_id']}")
    counts = {s: {k: sum(r["split"] == s and k in r["conditions"] for r in manifest)
                  for k in VARIANTS} for s in ("dev", "test")}
    version.setdefault("source_version_sha256", file_digest(tv2 / "version.json"))
    version.update(status="frozen_candidate" if candidate else "frozen", release_date=decisions["date"],
                   active_counts=counts, label_records_sha256=report["records_sha256"],
                   reviewers=review["reviewers"], test_evaluation="locked")
    if set(version["sha256"]) - RAW_FILES - REVIEW_FILES - RELEASE_FILES:
        raise ValueError("Unexpected input files in version.json")
    save(tv2 / "active_manifest.jsonl", manifest)
    for name in sorted(REVIEW_FILES | RELEASE_FILES):
        version["sha256"][name] = file_digest(tv2 / name)
    write_json(tv2 / "version.json", version)
    load_tv2_dir(tv2)
    return {"status": version["status"], "active_counts": counts, "review": review, "labels": report}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tv2-dir", type=Path, default=ROOT / "data/tv2")
    parser.add_argument("--labels", type=Path, default=ROOT / "eval/qa/label_check_20.csv")
    parser.add_argument("--candidate", action="store_true", help="Provisional snapshot after the first review")
    args = parser.parse_args()
    print(json.dumps(freeze(args.tv2_dir, args.labels, candidate=args.candidate), indent=2, ensure_ascii=False))
