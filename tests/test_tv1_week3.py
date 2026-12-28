"""TV1: enforce the day 14 lock and reproduce the frozen dev results on CPU."""

import tempfile
import unittest
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts import tv1_week3 as tv1
from eval.src.paired_metrics import C, F, R, S
from vi_typo_calib.data import VARIANTS

RESULTS = tv1.CURRENT / "per_item"
REFERENCE = tv1.ROOT / "eval/results/stats/bootstrap__dev.json"


class TV1ScopeTests(unittest.TestCase):
    def test_test_split_requires_all_permissions_before_loading_data(self):
        for flag, cfg, team in product((False, True), repeat=3):
            if flag and cfg and team:
                continue
            with self.subTest(flag=flag, cfg=cfg, team=team), self.assertRaises(PermissionError):
                tv1.check_scope("test", flag, {"evaluation": {"allow_test_eval": cfg}},
                                {"test_authorized": team})
        with self.assertRaises(ValueError):
            tv1.check_scope("dev", True, {}, {})
        with patch.object(tv1, "discover_completed_runs") as discover, patch.object(tv1, "verify_inputs") as verify:
            with self.assertRaises(PermissionError):
                tv1.analyze(None, None, split="test", allow_test=True)
            verify.assert_not_called()
            discover.assert_not_called()

    def test_checkpoint_provenance_and_incomplete_seed(self):
        metas, handoffs = {}, {}
        for m in (F, C, R, S):
            b = 0 if m == F else 17
            if m != F:
                handoffs[m, b] = (None, {"run_id": m, "checkpoint_files_sha256": {"file": m}})
            for k in VARIANTS:
                metas[m, b, k] = dict(tv2_data_status="frozen", trial_run=False, synthetic_run=False,
                                      model_id="model", dtype="float16" if m == F else "bfloat16",
                                      quant_run_id=m, calibration_seed=b, checkpoint_files_sha256={"file": m})
        self.assertEqual(len(tv1.verify_runs(metas, [17], 0, handoffs, "model")[0]), 12)
        with self.assertRaisesRegex(ValueError, "Missing completed"):
            tv1.verify_runs(metas, [17, 42], 0, handoffs, "model")
        for changes in (dict(quant_run_id="other"), dict(calibration_seed=42), dict(checkpoint_files_sha256={}),
                        dict(trial_run=True), dict(synthetic_run=True), dict(dtype="float16")):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                key = S, 17, "clean"
                tv1.verify_runs({**metas, key: {**metas[key], **changes}}, [17], 0, handoffs, "model")

    def test_clean_bootstrap_keeps_passage_multiplicity(self):
        def predictions(values):
            return pd.DataFrame(dict(correct=values, passage_id=["z", "a", "z"], answer=["A"] * 3))

        tables = {(R, 17, "clean"): predictions([1, 0, 1]), (S, 17, "clean"): predictions([0, 1, 0])}
        values = tv1.clean_contrast(tables, [17], np.array([[0, 2], [2, 0]]))
        self.assertAlmostEqual(values["point"], -1 / 3)
        self.assertAlmostEqual(values["ci95_low"], -.95)
        self.assertAlmostEqual(values["ci95_high"], .95)
        tables[S, 17, "clean"].loc[1, "passage_id"] = "z"
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            tv1.clean_contrast(tables, [17], np.array([[0, 2], [2, 0]]))


@unittest.skipUnless(REFERENCE.is_file() and RESULTS.is_dir(), "Frozen dev runs not in this bundle")
class DevAnalysisTests(unittest.TestCase):
    def test_reproduce_day14_stats_and_disagreements(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dev"
            report = tv1.analyze(RESULTS, Path(tmp))
            self.assertEqual((report["n_runs"], report["n_predictions"]), (30, 5290))
            ref = tv1.read(REFERENCE)
            for key, value in report["paired"].items():
                self.assertEqual(value, ref["paired"][key])
            self.assertEqual(report["tir_source_sha256"], ref["paired"]["tir_sha256"])
            self.assertEqual(tv1.read(path / "summary.json")["rs"], tv1.read(tv1.CURRENT / "rs_dev.json")["by_seed"])
            clean = next(r for r in ref["per_condition_all"]["contrasts"]
                         if r["condition"] == "clean" and r["contrast_id"] == "S_minus_R")
            for key in ("point", "ci95_low", "ci95_high"):
                self.assertAlmostEqual(report["clean_S_minus_R"][key], clean[key])
            pairs = pd.read_csv(path / "rs_pairs.csv")
            self.assertEqual(len(pairs), 3 * (177 + 175))
            self.assertFalse(pairs.duplicated(["seed", "condition", "item_id"]).any())
            diffs = pd.read_csv(path / "rs17_disagreements.csv")
            self.assertEqual(diffs.outcome.value_counts().to_dict(), {"only_S": 12, "only_R": 16})
            self.assertEqual((diffs.outcome_clean == diffs.outcome).sum(), 15)
            self.assertEqual((diffs.outcome_clean == "same").sum(), 13)
            tie = diffs[(diffs.item_id == "bele-86b2fe3fdd187b1c-2") & (diffs.condition == "swap_adjacent")].iloc[0]
            self.assertEqual((tie.R_pred, tie.S_pred, tie.answer), ("B", "D", "D"))
            self.assertEqual((tie.R_gamma, tie.R_margin, tie.S_margin), (0, 0, .125))
            self.assertEqual(tie.R_logp_B, tie.R_logp_D)
            table = pd.read_csv(path / "rs_comparison.csv")
            self.assertEqual(len(table), 6)
            np.testing.assert_allclose(table.B_T, table.G_T - table.clean_delta)
            self.assertTrue((table.only_S_correct + table.only_R_correct == table.same_winner_clean
                             + table.same_prediction_clean + table.both_wrong_different_clean
                             + table.opposite_winner_clean).all())
            self.assertEqual(len(pd.read_csv(path / "ct08_dev.csv")), 18)
            calibration = pd.read_csv(path / "calibration_dev.csv")
            self.assertEqual(calibration.shared_ids.tolist(), [2, 2, 4, 2, 2, 2])
            self.assertTrue((calibration.S_sensitivity_mean > calibration.R_sensitivity_mean).all())
            self.assertTrue((calibration.filter(like="ct08_delta_layer_") > 0).all().all())
            np.testing.assert_allclose(calibration.G_T_dev, table.G_T)
            effects = pd.read_csv(path / "effects.csv")
            self.assertEqual(effects[effects.primary].metric.tolist(), ["G"])
            self.assertEqual(effects[effects.hypothesis == "H1a"].condition.tolist(), ["strip_diacritics"])
            g = effects[effects.primary].iloc[0]
            self.assertTrue(pd.isna(g.n_items))
            self.assertAlmostEqual(g.point, 100 * report["paired"]["G"]["point"])
            self.assertEqual(g.ci_sign, "includes_zero")

    def test_preview_does_not_publish_a_primary_effect(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = tv1.analyze(RESULTS, Path(tmp), preview=True)
            path = Path(tmp) / "dev_seed17"
            self.assertEqual((report["n_runs"], report["n_predictions"]), (12, 2116))
            self.assertIsNone(report["paired"]["G"])
            self.assertFalse(pd.read_csv(path / "effects.csv").primary.any())
            self.assertEqual(set(pd.read_csv(path / "ct08_dev.csv").seed), {17})
            self.assertFalse((Path(tmp) / "dev").exists())

    def test_ct08_rejects_missing_and_modified_values(self):
        args = (tv1.read(tv1.ROOT / "configs/day14_protocol.json"),
                tv1.read(tv1.ROOT / "eval/results/diagnostics/day14_gate.json")["frozen_protocol_spec"],
                tv1.read(tv1.TV2 / "week2_manifest_refs.json")["runs"])
        raw = tv1.read(tv1.CURRENT / "ct08_all.json")
        raw["means"]["S17"]["0"][0] += 1
        with self.assertRaisesRegex(ValueError, "cosine mismatch"):
            tv1.compare_ct08(raw, *args)
        raw["comparisons"].pop()
        with self.assertRaisesRegex(ValueError, "Missing or duplicate"):
            tv1.compare_ct08(raw, *args)


if __name__ == "__main__":
    unittest.main()
