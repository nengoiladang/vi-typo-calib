"""CPU tests with small in-memory examples, independent of Kaggle artifacts."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.tv1_compare_dev import compare_dev, compare_seed
from scripts.tv1_week2 import PLAN, ROOT, TV2, check_behavioral, read_json
from vi_typo_calib.data import NOISE_TYPES, VARIANTS, digest, read_jsonl, write_json
from vi_typo_calib.review import compare_reviews, read_sheet
from vi_typo_calib.selection_analysis import analyze_pool, analyze_selections, spearman


class SelectionAnalysisTests(unittest.TestCase):
    def test_rank_ties_and_constant(self):
        self.assertAlmostEqual(spearman([2, 1, 1, 3], [3, 4, 2, 1]), -3 / (4.5 * 5) ** .5)
        self.assertIsNone(spearman([1, 1], [2, 3]))
        self.assertIsNone(spearman([1, 2], [3, 3]))
        with self.assertRaises(ValueError):
            spearman([1, 2], [3])

    def test_tir_excludes_target_and_keeps_sign_and_ties(self):
        strip, swap = NOISE_TYPES
        ids = ["b", "a", "c", "d"]
        scores = [{"id": key, "prefix_lengths": {"clean": 10, strip: 12, swap: 9},
                   "sensitivity": {strip: 1 if key in "ab" else -1, swap: int(key == "d")}}
                  for key in ids]
        candidates = {key: {"noise_metadata": {k: {"changed": 1, "eligible": 10, "actual": .1}
                                                for k in NOISE_TYPES}} for key in ids}
        high = {strip: {"top_ids": ["a"]}, swap: {"top_ids": ["d"]}}
        details, pools = analyze_pool(scores, candidates, high)
        self.assertEqual(len(details), 8)
        self.assertEqual(details["a", strip]["tir"], .2)
        self.assertEqual(details["a", swap]["tir"], -.1)
        self.assertFalse(details["b", strip]["in_top"])
        self.assertEqual(pools[0]["positive_scores"], 2)
        self.assertIsNone(pools[0]["spearman"])
        high[strip]["top_ids"] = ["b"]
        with self.assertRaisesRegex(ValueError, "quartile"):
            analyze_pool(scores, candidates, high)

    def test_overlap_counts_unique_ids_within_condition(self):
        def manifest(method, seed, names):
            return {"method": method, "seed": seed, "entries": [
                {"id": name, "variant": "clean", "useful_tokens": 11, "prefix_tokens": 10,
                 "original_tokens": 74, "continuation_tokens_kept": 1} for name in names]}

        groups, pairs = analyze_selections([manifest("mixed_random", 17, "ab"),
                                            manifest("mixed_sensitive", 17, "ab"),
                                            manifest("mixed_random", 42, "bc")], {})
        self.assertEqual(groups[0]["tokens_removed"], 126)
        self.assertEqual([p["shared"] for p in pairs], [2, 1])
        self.assertEqual([p["jaccard"] for p in pairs], [1, 1/3])


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.first = read_sheet(TV2 / "review_tv1.csv")
        self.second = [dict(r, reviewer="Reader B", reason="independent fixture") for r in reversed(self.first)]

    def compare(self):
        with patch("vi_typo_calib.review.read_sheet", side_effect=[self.first, self.second]):
            return compare_reviews(TV2)

    def test_incomplete_has_no_agreement_or_reasons(self):
        self.second[0]["reason"] = ""
        report = self.compare()
        self.assertEqual(report["completed_by_member"]["tv2"], 99)
        self.assertIsNone(report["agreement"])
        self.assertIsNone(report["disagreements"])

    def test_original_agreement_by_id_despite_identical_final_decision(self):
        row = next(r for r in self.second if r["noise_type"] == NOISE_TYPES[0] and r["decision"] == "keep")
        row.update(decision="revise", adjudication="keep")
        next(r for r in self.first if r["pair_id"] == row["pair_id"])["adjudication"] = "keep"
        report = self.compare()
        self.assertEqual(report["agreement"]["all"], {"pairs": 100, "same": 99, "rate": .99})
        self.assertEqual(report["agreement"][NOISE_TYPES[0]]["rate"], .98)
        self.assertEqual(report["agreement"][NOISE_TYPES[1]]["rate"], 1)
        self.assertEqual(report["disagreements"][0]["pair_id"], row["pair_id"])
        self.assertEqual(report["disagreements"][0]["tv2"]["reason"], row["reason"])

    def test_duplicate_sheet_and_mismatched_pairs_rejected(self):
        self.second = [dict(r, reviewer="Reader B") for r in self.first]
        with self.assertRaisesRegex(ValueError, "independently"):
            self.compare()
        self.second[0] = self.second[1]
        with self.assertRaisesRegex(ValueError, "source pairs"):
            self.compare()


class HandoffTests(unittest.TestCase):
    def test_missing_or_trial_predictions_cannot_fill_production_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            with self.assertRaisesRegex(ValueError, "Missing 18/18"):
                compare_dev(path)
            write_json(path / "mixed_sensitive__seed-17__clean__dev.meta.json",
                       {"trial_run": True, "synthetic_run": False})
            with self.assertRaisesRegex(ValueError, "trial"):
                compare_dev(path)

    @patch("scripts.tv1_compare_dev.check_dataset", return_value={"tv2_version_status": "fixture"})
    @patch("scripts.tv1_compare_dev.check_predictions", return_value={"ok": True, "synthetic_run": False})
    def test_compare_three_seeds_and_reject_checkpoint_change(self, qa, dataset):
        # Exercise file grouping separately from TV4 QA, with one fictitious item per table.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            for seed in (17, 42, 2026):
                for method in ("mixed_random", "mixed_sensitive"):
                    for kind in VARIANTS:
                        key = f"{method}__seed-{seed}__{kind}__dev"
                        meta = dict(config_id=method, seed=seed, condition=kind, split="dev",
                                    quant_run_id=f"fixture-{method}-{seed}", tv2_data_status="fixture",
                                    trial_run=False, synthetic_run=False)
                        write_json(path / f"{key}.meta.json", meta)
                        correct = method == "mixed_sensitive" and seed == 42 and kind != "clean"
                        (path / f"{key}.jsonl").write_text(
                            json.dumps({"item_id": "fixture", "correct": correct}), encoding="utf-8")
            result = compare_dev(path)
            self.assertEqual(result["G"], 1 / 3)
            self.assertAlmostEqual(result["G_sample_sd"], (1 / 3) ** .5)
            self.assertEqual(qa.call_args.args[-1], "dev")
            write_json(path / f"{key}.meta.json", dict(meta, quant_run_id="another-fixture"))
            with self.assertRaisesRegex(ValueError, "Checkpoint changed"):
                compare_dev(path)

    def test_five_groups_repeatable_inv_and_changed_dir_labels(self):
        groups = read_jsonl(ROOT / "data/tv1/behavioral.jsonl")
        self.assertEqual(digest(groups), read_json(PLAN)["behavioral_groups_digest"])
        self.assertEqual(check_behavioral(groups, 17), {"A": 6, "B": 5, "C": 4, "D": 5})
        groups[0]["directional_answer"] = groups[0]["answer"]
        with self.assertRaises(ValueError):
            check_behavioral(groups, 17)

    def test_rs_same_ids_for_clean_and_equal_weight_per_noise(self):
        strip, swap = NOISE_TYPES
        r = {"clean": {"a": 0, "b": 0, "c": 1}, strip: {"a": 0, "b": 0, "c": 0}, swap: {"a": 1}}
        s = {"clean": {"a": 1, "b": 1, "c": 1}, strip: {"c": 0, "a": 0, "b": 1}, swap: {"a": 1}}
        report = compare_seed(r, s)
        self.assertEqual(report[strip]["G_T"], 1/3)
        self.assertAlmostEqual(report[strip]["B_T"], -1/3)
        self.assertEqual(report[swap]["B_T"], -1)
        self.assertEqual(report["G"], 1/6)
        s[swap] = {"b": 1}
        with self.assertRaisesRegex(ValueError, "paired"):
            compare_seed(r, s)
