"""Week 1 semantic review and selection of eligible question/condition IDs. No model outputs."""

import csv
import json
from collections import Counter
from datetime import date
from pathlib import Path

from .data import NOISE_TYPES, VARIANTS, read_jsonl

RAW_FILES = {
    "calibration_manifest.jsonl", "candidates.jsonl", "dedup.jsonl", "dev.jsonl",
    "dev_manifest.jsonl", "exclude_documents.json", "missing_pairs.json", "pilot20.jsonl",
    "test.jsonl", "test_manifest.jsonl",
}
REVIEW_FILES = {"review_tv1.csv", "review_tv2.csv"}
RELEASE_FILES = {"adjudication.json", "active_manifest.jsonl"}
MEMBERS = ("tv1", "tv2")


def read_sheet(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _completed(row):
    try:
        date.fromisoformat(row["reviewed_at"][:10])
    except (ValueError, TypeError):
        return False
    return (row["decision"] in ("keep", "revise", "exclude")
            and bool(row["reason"].strip()) and bool(row["reviewer"].strip()))


def _matches_source(row, sources):
    qid, kind = row["question_id"], row["noise_type"]
    raw = sources.get(qid)
    return (raw is not None and kind in NOISE_TYPES and row["pair_id"] == f"{qid}/{kind}"
            and raw["document_id"] == row["document_id"] and raw["question"] == row["clean_question"]
            and raw["noisy_questions"].get(kind) == row["noisy_question"] != row["clean_question"])


def review_status(tv2_dir):
    """Check completeness and consistency of the two archived sheets."""
    return _review_details(tv2_dir)[0]


def _review_details(tv2_dir):
    tv2 = Path(tv2_dir)
    sources = {r["question_id"]: r for s in ("dev", "test") for r in read_jsonl(tv2 / f"{s}.jsonl")}
    sheets = {m: read_sheet(tv2 / f"review_{m}.csv") for m in MEMBERS}
    indices = {m: {r["pair_id"]: r for r in rows} for m, rows in sheets.items()}
    a, b = indices.values()
    valid = (a.keys() == b.keys() and all(
        len({r["question_id"] for r in rows}) == len(rows) == len(indices[m]) == 100
        and Counter(r["noise_type"] for r in rows) == dict.fromkeys(NOISE_TYPES, 50)
        and all(_matches_source(r, sources) for r in rows)
        for m, rows in sheets.items()))
    completed = {m: sum(_completed(r) for r in rows) for m, rows in sheets.items()}
    reviewers = {m: sorted({r["reviewer"].strip() for r in rows if _completed(r)})
                 for m, rows in sheets.items()}
    identities = [{name.casefold() for name in names} for names in reviewers.values()]
    distinct = all(len(group) == 1 for group in identities) and identities[0].isdisjoint(identities[1])
    duplicated = valid and all(
        (x["decision"], x["reason"].strip()) == (b[k]["decision"], b[k]["reason"].strip())
        for k, x in a.items())
    final = {}
    disagreements = []
    for key in sorted(a.keys() & b.keys()):
        x, y = a[key], b[key]
        if not (_completed(x) and _completed(y)):
            continue
        if x["decision"] != y["decision"]:
            disagreements.append(key)
        # A pending revision requires a new variant and a new review.
        if distinct and not duplicated and x["adjudication"] == y["adjudication"] in ("keep", "exclude"):
            if x["decision"] == y["decision"] and x["adjudication"] != x["decision"]:
                continue
            final[key] = x["adjudication"]
    unresolved = len(a.keys() | b.keys()) - len(final)
    status = {"sample_valid": valid, "completed_by_member": completed, "reviewers": reviewers,
              "distinct_reviewers": distinct, "disagreements": disagreements,
              "unresolved_pairs": unresolved, "adjudicated": dict(Counter(final.values())),
              "review_complete": valid and unresolved == 0 and distinct}
    return status, indices, duplicated


def compare_reviews(tv2_dir):
    """Compare the two recorded decisions by pair_id. Agreement is descriptive only."""
    status, sheets, duplicated = _review_details(tv2_dir)
    if not status["sample_valid"]:
        raise ValueError("Expected the same 100 source pairs, 50 per noise type")
    result = {"completed_by_member": status["completed_by_member"], "reviewers": status["reviewers"],
              "unresolved_pairs": status["unresolved_pairs"], "agreement": None, "disagreements": None}
    if any(n < 100 for n in status["completed_by_member"].values()):
        return result
    if not status["distinct_reviewers"] or duplicated:
        raise ValueError("Use distinct reviewer IDs and verify independently that neither sheet was copied.")

    a, b = sheets["tv1"], sheets["tv2"]
    result["agreement"] = {}
    for kind in ("all", *NOISE_TYPES):
        keys = [k for k, row in a.items() if kind == "all" or row["noise_type"] == kind]
        same = sum(a[k]["decision"] == b[k]["decision"] for k in keys)
        result["agreement"][kind] = {"pairs": len(keys), "same": same, "rate": same / len(keys)}
    result["disagreements"] = [
        {"pair_id": k, "noise_type": a[k]["noise_type"],
         **{m: {field: rows[k][field] for field in ("decision", "reason")} for m, rows in sheets.items()}}
        for k in status["disagreements"]
    ]
    return result


def active_manifest(tv2_dir, decisions, *, candidate=False):
    """Apply source exclusions to all conditions, and semantic exclusions only to their own pair."""
    tv2 = Path(tv2_dir)
    review = review_status(tv2)
    if not review["sample_valid"] or not (review["review_complete"] or candidate):
        raise ValueError("Two completed reviews of the same 100 source pairs and final decisions required")
    sheet = {r["pair_id"]: r for r in read_sheet(tv2 / "review_tv1.csv")}
    if candidate and review["completed_by_member"]["tv1"] != len(sheet):
        raise ValueError("Candidate needs a completed first review")
    raw = [r for split in ("dev", "test") for r in read_jsonl(tv2 / f"{split}.jsonl")]
    by_id = {r["question_id"]: r for r in raw}
    labels = decisions["exclude_questions"]
    pairs = decisions["exclude_pairs"]
    for qid, entry in labels.items():
        row = by_id.get(qid)
        if (not row or entry["split"] != row["split"] or not entry["reason"].strip()
                or entry["source_answer"] != "ABCD"[int(row["correct_answer_num"]) - 1]):
            raise ValueError(f"Invalid source label exclusion: {qid}")
        if entry["evidence"] == "label_check_20":
            if row["split"] != "dev":
                raise ValueError(f"Manual label check must be dev only: {qid}")
        elif entry["evidence"] != "semantic_review" or not any(r["question_id"] == qid for r in sheet.values()):
            raise ValueError(f"No review evidence for {qid}")
    if any(key not in sheet or not reason.strip() or sheet[key]["question_id"] in labels
           for key, reason in pairs.items()):
        raise ValueError("Invalid or redundant excluded pair")
    if not candidate:
        reasons = decisions["disagreement_reasons"]
        if set(reasons) != set(review["disagreements"]) or not all(v.strip() for v in reasons.values()):
            raise ValueError("Record the rationale for every disagreement")
    for key, r in sheet.items():
        excluded = key in pairs or r["question_id"] in labels
        decision = r["decision" if candidate else "adjudication"]
        if decision != ("exclude" if excluded else "keep"):
            raise ValueError(f"Exclusion list and review differ: {key}")
    return [{"question_id": q["question_id"], "document_id": q["document_id"], "split": q["split"],
             "conditions": [kind for kind in VARIANTS if kind == "clean" or
                            (kind in q["noisy_questions"] and f"{q['question_id']}/{kind}" not in pairs)]}
            for q in raw if q["question_id"] not in labels]


def release_manifest(tv2, version):
    """Reconstruct the release from its evidence so a status string alone cannot unlock evaluation."""
    status = version["status"]
    if status == "pending_independent_review" and not (tv2 / "adjudication.json").exists():
        return None
    if status not in ("frozen", "frozen_candidate"):
        raise ValueError(f"Invalid release status: {status}")
    required = RAW_FILES | REVIEW_FILES | RELEASE_FILES
    if not required.issubset(version["sha256"]):
        raise ValueError("Missing release checksums")
    decisions = json.loads((tv2 / "adjudication.json").read_text(encoding="utf-8"))
    expected = active_manifest(tv2, decisions, candidate=status == "frozen_candidate")
    if version["reviewers"] != review_status(tv2)["reviewers"] or version["release_date"] != decisions["date"]:
        raise ValueError("Version does not match review metadata")
    if read_jsonl(tv2 / "active_manifest.jsonl") != expected:
        raise ValueError("Active manifest differs from review decisions")
    return expected
