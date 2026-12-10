"""Read-only readiness checks for the two independent semantic review sheets."""

import csv
from collections import Counter
from pathlib import Path


def review_status(tv2_dir):
    sheets = {}
    for member in ("tv1", "tv2"):
        with (Path(tv2_dir) / f"review_{member}.csv").open(encoding="utf-8-sig", newline="") as stream:
            sheets[member] = list(csv.DictReader(stream))
    indices = {m: {r["pair_id"]: r for r in rows} for m, rows in sheets.items()}
    valid_sample = (len(indices["tv1"]) >= 100 and indices["tv1"].keys() == indices["tv2"].keys()
                    and all(len(rows) == len(indices[m]) for m, rows in sheets.items())
                    and all(Counter(r["noise_type"] for r in rows) == {"strip_diacritics": 50, "swap_adjacent": 50}
                            for rows in sheets.values()))
    completed = {m: sum(r["decision"] in ("keep", "revise", "exclude") and bool(r["reason"].strip())
                         and bool(r["reviewed_at"].strip()) and bool(r["reviewer"].strip()) for r in rows)
                 for m, rows in sheets.items()}
    unresolved = []
    for pair in sorted(indices["tv1"].keys() | indices["tv2"].keys()):
        a, b = indices["tv1"].get(pair), indices["tv2"].get(pair)
        if not a or not b or a["adjudication"] not in ("keep", "revise", "exclude") or a["adjudication"] != b["adjudication"]:
            unresolved.append(pair)
        elif a["reviewer"].strip() == b["reviewer"].strip():
            unresolved.append(pair)
    return {"sample_valid": valid_sample, "completed_by_member": completed,
            "unresolved_pairs": len(unresolved),
            "review_complete": valid_sample and all(v == len(sheets[m]) for m, v in completed.items()) and not unresolved,
            "note": "Review completion alone does not freeze data: apply revise/exclude decisions, regenerate hashes and record the frozen version."}
