"""CPU-only checks for the Week 1 review, immutable input evidence and filtered dev evaluation."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from eval.src.data_belebele import check_dataset, label_status, load_source, load_tv2_dir
from scripts.reviewed_dev import matching_ids
from vi_typo_calib.data import file_digest
from vi_typo_calib.review import active_manifest, read_sheet, release_manifest, review_status

ROOT = Path(__file__).resolve().parents[1]
TV2 = ROOT / "data/tv2"
LABELS = ROOT / "eval/qa/label_check_20.csv"


class Week1ReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw, cls.version = load_source(TV2)
        cls.active, cls.summary = load_tv2_dir(TV2)
        cls.decisions = json.loads((TV2 / "adjudication.json").read_text(encoding="utf-8"))

    def test_kept_content_is_unchanged_and_exclusions_are_scoped(self):
        raw = self.raw.set_index("item_id")
        df = self.active.set_index("item_id")
        self.assertEqual(set(raw.index) - set(df.index), set(self.decisions["exclude_questions"]))
        self.assertEqual(raw.loc["bele-e4963e8206d39259-2", "answer"], "C")
        unchanged = ["answer", "split", "passage_id", "question", "passage", "choice_A", "choice_B", "choice_C", "choice_D"]
        self.assertTrue(df[unchanged].equals(raw.loc[df.index, unchanged]))
        removed = set()
        for kind in ("strip_diacritics", "swap_adjacent"):
            col = "question_" + kind
            changed = df[col] != raw.loc[df.index, col]
            self.assertTrue((df.loc[changed, col] == "").all())
            removed.update(qid + "/" + kind for qid in df.index[changed])
        self.assertEqual(removed, set(self.decisions["exclude_pairs"]))
        self.assertEqual(len(df), 897)

    def test_label_flag_only_resolved_after_exclusion_of_original_question(self):
        report = label_status(self.raw, LABELS, self.decisions, set(self.active.item_id))
        self.assertTrue(report["accepted"])
        self.assertEqual(report["flagged_items"], ["bele-e4963e8206d39259-2"])
        self.assertEqual(report["records_sha256"], self.version["label_records_sha256"])
        self.assertFalse(label_status(self.raw, LABELS, self.decisions, set(self.raw.item_id))["accepted"])
        altered = copy.deepcopy(self.decisions)
        altered["exclude_questions"]["bele-e4963e8206d39259-2"]["source_answer"] = "D"
        self.assertFalse(label_status(self.raw, LABELS, altered, set(self.active.item_id))["accepted"])
        reselected = label_status(self.active, LABELS, self.decisions, set(self.active.item_id))
        self.assertFalse(reselected["sample_valid"])

    def test_missing_or_duplicated_reviewer_cannot_approve(self):
        sheet = read_sheet(TV2 / "review_tv1.csv")
        for row in sheet:
            row["adjudication"] = row["decision"]
        with patch("vi_typo_calib.review.read_sheet", return_value=sheet):
            self.assertFalse(review_status(TV2)["review_complete"])
            with self.assertRaisesRegex(ValueError, "Two completed"):
                active_manifest(TV2, self.decisions)
        renamed = [dict(r, reviewer="fixture-B") for r in sheet]
        with patch("vi_typo_calib.review.read_sheet", side_effect=[sheet, renamed]):
            self.assertFalse(review_status(TV2)["review_complete"])
        sheet[0]["noisy_question"] += "!"
        with patch("vi_typo_calib.review.read_sheet", return_value=sheet):
            self.assertFalse(review_status(TV2)["sample_valid"])

    def test_disagreement_needs_a_reason_even_when_final_columns_match(self):
        # Independent test fixtures only in memory. No changes to the recorded reviews.
        a = read_sheet(TV2 / "review_tv1.csv")
        for r in a:
            r["adjudication"] = r["adjudication"] or r["decision"]
            r["decision"] = r["adjudication"]
        b = [dict(r, reviewer="fixture-B", reason="test fixture") for r in a]
        b[0]["decision"] = "exclude" if a[0]["decision"] == "keep" else "keep"
        decisions = dict(self.decisions, disagreement_reasons={})
        with patch("vi_typo_calib.review.read_sheet", side_effect=lambda path: a if path.name == "review_tv1.csv" else b):
            with self.assertRaisesRegex(ValueError, "rationale"):
                active_manifest(TV2, decisions)
            decisions["disagreement_reasons"][a[0]["pair_id"]] = "fixture"
            self.assertEqual(len(active_manifest(TV2, decisions)), len(self.active))
            b[0]["adjudication"] = "revise"
            self.assertFalse(review_status(TV2)["review_complete"])

    def test_manifest_and_version_are_bound_to_review(self):
        self.assertTrue(review_status(TV2)["sample_valid"])
        missing = copy.deepcopy(self.version)
        del missing["sha256"]["review_tv1.csv"]
        with self.assertRaisesRegex(ValueError, "Missing release checksums"):
            release_manifest(TV2, missing)
        if not review_status(TV2)["review_complete"]:
            with self.assertRaisesRegex(ValueError, "Two completed"):
                release_manifest(TV2, dict(self.version, status="frozen"))
        changed = copy.deepcopy(self.decisions)
        changed["exclude_pairs"].clear()
        with self.assertRaisesRegex(ValueError, "review differ"):
            active_manifest(TV2, changed, candidate=self.version["status"] == "frozen_candidate")

    def test_stale_or_edited_parquet_cannot_supply_predictions(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            raw, active = p / "raw.parquet", p / "belebele_vie.parquet"
            self.raw.to_parquet(raw, index=False)
            self.active.to_parquet(active, index=False)
            self.assertEqual(len(matching_ids(raw, active, "clean")), 179)
            altered = self.active.copy()
            altered.loc[altered.split == "dev", "choice_D"] = "changed"
            altered.to_parquet(active, index=False)
            (p / "split_summary.json").write_text(json.dumps(
                dict(self.summary, parquet_sha256=file_digest(active))), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Stale or modified"):
                check_dataset(active, TV2)
            with self.assertRaisesRegex(ValueError, "New dev inference needed"):
                matching_ids(raw, active, "clean")
