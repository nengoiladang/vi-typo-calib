"""TV4 data layer: read TV2's frozen-by-ID Belebele vie_Latn dev/test files and normalise them.

Schema contract (TV2, docs/tv2_week1.md):
  question_id -> item_id, document_id -> passage_id, flores_passage -> passage,
  mc_answer1..4 -> choice_A..D, correct_answer_num "1".."4" -> A..D,
  noisy_questions.{strip_diacritics,swap_adjacent} -> condition questions.
IDs are NOT regenerated. Split comes from TV2 manifests. Nothing is invented: the 2 dev (8 test)
questions lacking a valid swap_adjacent variant stay empty and are excluded from that condition.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
import unicodedata
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vi_typo_calib.data import file_digest  # noqa: E402  (read-only reuse of TV1's hash helper)

LETTERS = ("A", "B", "C", "D")
ANSWER_MAP = {"1": "A", "2": "B", "3": "C", "4": "D"}
CONDITIONS = ("clean", "strip_diacritics", "swap_adjacent")  # same names as TV1 VARIANTS
SPLIT_STATUS_DEFAULT = "official_tv2_v1_pending_review"

COLUMNS = [
    "item_id", "passage_id", "split", "split_status", "passage", "question",
    "question_strip_diacritics", "question_swap_adjacent",
    "choice_A", "choice_B", "choice_C", "choice_D", "answer", "link", "question_number",
]


def nfc(text: Any) -> str:
    return unicodedata.normalize("NFC", "" if text is None else str(text)).strip()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def map_answer(raw: Any) -> str:
    key = str(raw).strip()
    if key in ANSWER_MAP:
        return ANSWER_MAP[key]
    if key.upper() in LETTERS:
        return key.upper()
    raise ValueError(f"Invalid correct_answer_num: {raw!r} (expected '1'..'4')")


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except ValueError as exc:
                    raise ValueError(f"{path}:{number}: invalid JSON: {exc}") from exc
    if not rows:
        raise ValueError(f"{path}: empty file")
    return rows


def question_for(row: dict, condition: str) -> str:
    """Question text for a condition; '' when TV2 has no valid variant (swap_adjacent gaps)."""
    if condition == "clean":
        return row["question"]
    if condition == "strip_diacritics":
        return row["question_strip_diacritics"]
    if condition == "swap_adjacent":
        return row["question_swap_adjacent"]
    raise ValueError(f"Unknown condition {condition!r}; expected one of {CONDITIONS}")


def load_tv2_dir(tv2_dir: str | Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Normalise TV2's dev/test (+manifests, missing_pairs, version) and assert every contract rule."""
    tv2 = Path(tv2_dir)
    version = json.loads((tv2 / "version.json").read_text(encoding="utf-8"))
    for name, expected in version["sha256"].items():
        if not (tv2 / name).is_file() or file_digest(tv2 / name) != expected:
            raise ValueError(f"TV2 source checksum mismatch: {name}")
    missing_pairs = json.loads((tv2 / "missing_pairs.json").read_text(encoding="utf-8"))
    if any(len(m) != 3 or m[1] != "swap_adjacent" for m in missing_pairs):
        raise ValueError("missing_pairs.json: unexpected entry; only swap_adjacent gaps are handled")
    missing_ids = {m[0] for m in missing_pairs}

    records: list[dict] = []
    manifests: dict[str, list[dict]] = {}
    for split in ("dev", "test"):
        raw = read_jsonl(tv2 / f"{split}.jsonl")
        manifests[split] = read_jsonl(tv2 / f"{split}_manifest.jsonl")
        for row in raw:
            if row.get("split") != split:
                raise ValueError(f"{row.get('question_id')}: split field {row.get('split')!r} != file split {split!r}")
            noisy = row.get("noisy_questions") or {}
            strip_q = nfc(noisy.get("strip_diacritics"))
            swap_q = nfc(noisy.get("swap_adjacent"))
            if not strip_q:
                raise ValueError(f"{row['question_id']}: missing strip_diacritics variant (not listed in missing_pairs.json)")
            records.append({
                "item_id": row["question_id"],
                "passage_id": row["document_id"],
                "split": split,
                "split_status": SPLIT_STATUS_DEFAULT if version.get("status") == "pending_independent_review"
                                else f"official_tv2_{version.get('status')}",
                "passage": nfc(row["flores_passage"]),
                "question": nfc(row["question"]),
                "question_strip_diacritics": strip_q,
                "question_swap_adjacent": swap_q,
                "choice_A": nfc(row["mc_answer1"]),
                "choice_B": nfc(row["mc_answer2"]),
                "choice_C": nfc(row["mc_answer3"]),
                "choice_D": nfc(row["mc_answer4"]),
                "answer": map_answer(row["correct_answer_num"]),
                "link": row.get("link", ""),
                "question_number": str(row.get("question_number", "")),
            })
    df = pd.DataFrame(records)[COLUMNS]

    # ---- contract assertions -------------------------------------------------------------
    assert df["item_id"].is_unique, "question_id must be unique across dev+test"
    for col in ("choice_A", "choice_B", "choice_C", "choice_D", "passage", "question"):
        assert (df[col] != "").all(), f"empty {col}"
    assert set(df["answer"]) <= set(LETTERS)
    dev_docs = set(df.loc[df["split"] == "dev", "passage_id"])
    test_docs = set(df.loc[df["split"] == "test", "passage_id"])
    assert not (dev_docs & test_docs), f"document_id leaks across dev/test: {sorted(dev_docs & test_docs)[:3]}"
    # one passage text per document_id (passage never altered between rows)
    assert (df.groupby("passage_id")["passage"].nunique() == 1).all(), "a document_id has several passage texts"
    # manifests agree row-for-row with data files (IDs only are compared)
    for split in ("dev", "test"):
        man = {m["question_id"]: (m["document_id"], m["split"]) for m in manifests[split]}
        assert len(man) == len(manifests[split]), f"{split}_manifest has duplicate question_id"
        sub = df[df["split"] == split]
        got = {r.item_id: (r.passage_id, r.split) for r in sub.itertuples()}
        assert got == man, f"{split}.jsonl does not match {split}_manifest.jsonl"
    # declared counts
    declared = version.get("questions", {})
    for split in ("dev", "test"):
        if declared.get(split) is not None:
            assert int((df["split"] == split).sum()) == declared[split], f"{split} count != version.json"
    # swap gaps == missing_pairs.json exactly
    actual_missing = set(df.loc[df["question_swap_adjacent"] == "", "item_id"])
    assert actual_missing == missing_ids, "swap_adjacent gaps differ from missing_pairs.json"

    summary = build_summary(df, version, tv2, missing_pairs)
    return df, summary


def build_summary(df: pd.DataFrame, version: dict, tv2: Path, missing_pairs: list) -> dict[str, Any]:
    out: dict[str, Any] = {
        "split_status": SPLIT_STATUS_DEFAULT if version.get("status") == "pending_independent_review"
                        else f"official_tv2_{version.get('status')}",
        "tv2_version_status": version.get("status"),
        "tv2_seed": version.get("seed"),
        "tv2_version_json_sha256": file_digest(tv2 / "version.json"),
        "source_sha256": {name: file_digest(tv2 / f"{name}.jsonl") for name in ("dev", "test", "dev_manifest", "test_manifest")}
                         | {"missing_pairs": file_digest(tv2 / "missing_pairs.json")},
        "note": "Provisional until TV1/TV2 finish independent 100-pair review; re-run data_belebele.py on the frozen TV2 version.",
        "total_items": int(len(df)),
        "total_passages": int(df["passage_id"].nunique()),
        "missing_swap_adjacent_ids": sorted(m[0] for m in missing_pairs if m[0] in set(df["item_id"])),
    }
    for split in ("dev", "test"):
        sub = df[df["split"] == split]
        out[split] = {
            "n_passages": int(sub["passage_id"].nunique()),
            "n_items": int(len(sub)),
            "n_items_by_condition": {
                "clean": int(len(sub)),
                "strip_diacritics": int((sub["question_strip_diacritics"] != "").sum()),
                "swap_adjacent": int((sub["question_swap_adjacent"] != "").sum()),
            },
            "answer_distribution": {c: int((sub["answer"] == c).sum()) for c in LETTERS},
            "passage_ids": sorted(sub["passage_id"].unique().tolist()),  # IDs only
        }
    return out


def export_label_check(df: pd.DataFrame, path: str | Path, *, seed: int = 42, count: int = 20) -> Path:
    """20 fixed-seed DEV questions for HUMAN verification. Verdict/notes columns are intentionally empty."""
    dev = df[df["split"] == "dev"].sort_values("item_id").reset_index(drop=True)
    if len(dev) < count:
        raise ValueError(f"dev has {len(dev)} items < {count}")
    idx = sorted(random.Random(seed).sample(range(len(dev)), count))
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["item_id", "passage_id", "đoạn văn", "câu hỏi", "A", "B", "C", "D",
              "nhãn trong dữ liệu", "kết luận người kiểm (đúng/sai)", "ghi chú"]
    rows = []
    for r in dev.iloc[idx].itertuples():
        rows.append({"item_id": r.item_id, "passage_id": r.passage_id, "đoạn văn": r.passage,
                     "câu hỏi": r.question, "A": r.choice_A, "B": r.choice_B, "C": r.choice_C,
                     "D": r.choice_D, "nhãn trong dữ liệu": r.answer,
                     "kết luận người kiểm (đúng/sai)": "", "ghi chú": ""})
    if out.exists():
        with out.open(encoding="utf-8-sig", newline="") as stream:
            existing = list(csv.DictReader(stream))
        content_fields = fields[:-2]
        if len(existing) != len(rows) or any(any(a.get(k) != b[k] for k in content_fields)
                                             for a, b in zip(existing, rows)):
            raise FileExistsError(f"{out}: sample changed; choose a new review file to preserve human verdicts")
        return out
    with out.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return out


def load_split(parquet_path: str | Path, split: str, condition: str, limit: int | None = None) -> list[dict]:
    """Items of one split for one condition, sorted by item_id. `question` is replaced by the condition's text.

    Items without a valid variant (swap_adjacent gaps) are dropped. Passage/choices/answer are untouched.
    """
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown condition {condition!r}")
    if limit is not None and (type(limit) is not int or limit <= 0):
        raise ValueError("limit must be a positive integer")
    df = pd.read_parquet(parquet_path)
    sub = df[df["split"] == split].sort_values("item_id").reset_index(drop=True)
    if sub.empty:
        raise ValueError(f"No rows for split={split!r} in {parquet_path}")
    items = []
    for row in sub.to_dict(orient="records"):
        question = question_for(row, condition)
        if not question:
            continue
        item = dict(row)
        item["question"] = question
        item["condition"] = condition
        item["question_variant_hash"] = sha256_text(question)
        items.append(item)
    return items[:limit] if limit is not None else items


def main() -> None:
    ap = argparse.ArgumentParser(description="Normalise TV2 Belebele vie_Latn dev/test for TV4.")
    ap.add_argument("--tv2-dir", default=str(ROOT / "data" / "tv2"))
    ap.add_argument("--out-parquet", default=str(ROOT / "eval" / "data" / "belebele_vie.parquet"))
    ap.add_argument("--out-csv", default=str(ROOT / "eval" / "data" / "belebele_vie.csv"))
    ap.add_argument("--out-summary", default=str(ROOT / "eval" / "data" / "split_summary.json"))
    ap.add_argument("--out-label-check", default=str(ROOT / "eval" / "qa" / "label_check_20.csv"))
    ap.add_argument("--label-seed", type=int, default=42)
    args = ap.parse_args()

    df, summary = load_tv2_dir(args.tv2_dir)
    for p in (args.out_parquet, args.out_csv, args.out_summary):
        Path(p).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out_parquet, index=False)
    df.to_csv(args.out_csv, index=False, encoding="utf-8-sig")
    summary["parquet_sha256"] = file_digest(args.out_parquet)
    Path(args.out_summary).write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    label_path = export_label_check(df, args.out_label_check, seed=args.label_seed)
    print(json.dumps({
        "split_status": summary["split_status"],
        "dev": {k: summary["dev"][k] for k in ("n_passages", "n_items", "n_items_by_condition")},
        "test": {k: summary["test"][k] for k in ("n_passages", "n_items", "n_items_by_condition")},
        "label_check_20": label_path.name,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
