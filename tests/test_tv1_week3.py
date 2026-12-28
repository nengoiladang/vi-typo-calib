"""TV1: enforce the day 14 lock and reproduce the frozen dev results on CPU."""

import hashlib
import tempfile
import unittest
from itertools import product
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pandas as pd

from scripts import build_tv1_week3 as bundle, tv1_week3 as tv1
from eval.src.data_belebele import load_split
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
        with patch("eval.src.week3_protocol.DECISION", tv1.ROOT / "configs/day14_protocol.json"), \
                patch.object(tv1, "discover_completed_runs") as discover, patch.object(tv1, "verify_inputs") as verify:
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

    def test_hypotheses_keep_negative_and_undefined_evidence(self):
        for point, low, high, expected in [
            (-.02, -.04, -.01, "opposes"), (.03, 0, .04, "inconclusive"),
            (None, None, None, "undefined"), (.01, .005, .03, "supports"),
        ]:
            stats = dict(point=point, ci95_low=low, ci95_high=high, undefined_draws=0)
            rows = list(tv1.evidence_rows({"by_error": {}, "G": stats}, stats, "dev", 10))
            self.assertEqual(rows[-1]["evidence"], expected)
            self.assertEqual(rows[0]["evidence"], "")

    def test_incomplete_cross_seed_item_rejected(self):
        cases = pd.DataFrame(dict(
            split=["dev"] * 3, condition=["swap_adjacent"] * 3, passage_id=["p"] * 3,
            item_id=["a", "b", "a"], seed=[17, 17, 42], answer=["B"] * 3,
            clean_state=["both_correct"] * 3, noisy_state=["only_R", "both_wrong", "only_S"]))
        with self.assertRaisesRegex(ValueError, "Incomplete pairing"):
            tv1.across_seeds(cases, [17, 42])

    def test_zip_has_verifiable_checksums_and_no_partial_replacement(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, archive = root / "a", root / "handoff.zip"
            source.write_bytes(b"dev")
            bundle.write_archive(archive, {"a": source})
            original = archive.read_bytes()
            with self.assertRaises(FileNotFoundError):
                bundle.write_archive(archive, {"a": source, "b": root / "missing"})
            self.assertEqual(archive.read_bytes(), original)
            self.assertFalse(list(root.glob("*.tmp")))
            with ZipFile(archive) as z:
                self.assertEqual(z.read("SHA256SUMS").decode(), hashlib.sha256(z.read("a")).hexdigest() + "  a\n")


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
            self.assertEqual(diffs.clean_state.value_counts().to_dict(),
                             {"only_R": 9, "only_S": 6, "both_correct": 7, "both_wrong": 6})
            self.assertTrue((diffs.F_transition == "same").all())
            self.assertEqual((diffs.R_gamma.eq(0) | diffs.S_gamma.eq(0)).sum(), 2)
            tie = diffs[(diffs.item_id == "bele-86b2fe3fdd187b1c-2") & (diffs.condition == "swap_adjacent")].iloc[0]
            self.assertEqual((tie.R_pred, tie.S_pred, tie.answer), ("B", "D", "D"))
            self.assertEqual((tie.R_gamma, tie.R_margin, tie.S_margin), (0, 0, .125))
            self.assertEqual(tie.R_logp_B, tie.R_logp_D)
            self.assertEqual((tie.edits, tie.R_rival, tie.S_transition), ("trong→trnog", "B", "wrong_to_correct"))
            for name in "FRS":
                np.testing.assert_allclose(pairs[name + "_margin_drop"],
                                           pairs[name + "_gold_logp_drop"] - pairs[name + "_rival_logp_drop"],
                                           atol=1e-12)
            np.testing.assert_allclose(pairs.S_minus_R_margin, pairs.S_minus_R_gold_logp - pairs.S_minus_R_rival_logp,
                                       atol=1e-12)
            stability = pd.read_csv(path / "rs_by_item.csv")
            self.assertEqual(stability.groupby("condition").size().tolist(), [177, 175])
            self.assertEqual(stability.groupby("condition").winner_reversed.sum().tolist(), [5, 6])
            transitions = pd.read_csv(path / "rs_transitions.csv")
            counts = transitions.groupby(["seed", "condition"])[["n", "B_sum"]].sum()
            table = pd.read_csv(path / "rs_comparison.csv")
            self.assertEqual(len(table), 6)
            np.testing.assert_array_equal(counts.n, table.n)
            np.testing.assert_allclose(counts.B_sum / counts.n, table.B_T)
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
            self.assertEqual(g.evidence, "inconclusive")
            self.assertEqual(effects.loc[effects.hypothesis == "H1a", "evidence"].item(), "supports")
            self.assertTrue((effects.scope == "dev").all())

    @unittest.skipUnless((tv1.ROOT / ".cache/raw/tokenizer.json").is_file(), "Requires the pinned tokenizer")
    def test_question_only_tokenizer_reproduces_tv2_on_dev(self):
        parquet = tv1.ROOT / tv1.load_config()["data"]["parquet"]
        items = {k: load_split(parquet, "dev", k) for k in VARIANTS}
        measured, _ = tv1.tokenize_questions(items)
        saved, _ = tv1.question_features("dev", items)
        pd.testing.assert_frame_equal(measured.sort_index(), saved.sort_index(), check_exact=True)

    def test_second_stage_excludes_final_seed_and_aggregate(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = tv1.analyze(RESULTS, Path(tmp), through_seed42=True)
            path = Path(tmp) / "dev_through42"
            self.assertEqual((report["n_runs"], report["n_predictions"]), (21, 3703))
            self.assertEqual(report["seeds"], [17, 42])
            self.assertIsNone(report["paired"]["G"])
            effects = pd.read_csv(path / "effects.csv")
            self.assertFalse(effects.primary.any())
            self.assertTrue(effects.evidence.isna().all())
            self.assertTrue((effects.scope == "preview").all())
            self.assertNotIn("noisy_state_2026", pd.read_csv(path / "rs_by_item.csv").columns)
            self.assertFalse((Path(tmp) / "dev").exists())

    @unittest.skipUnless((tv1.ROOT / "outputs/week1/quant_trial/checkpoint/tokenizer.json").is_file(),
                         "Full week 1 archive required")
    def test_bundle_replays_calibration_and_includes_only_named_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            output, archive = Path(tmp) / "results", Path(tmp) / "tv1.zip"
            (output / "dev").mkdir(parents=True)
            (output / "dev/unrelated.csv").write_bytes(b"unrelated")
            bundle.build(archive, output=output)
            with ZipFile(archive) as z:
                lines = z.read("SHA256SUMS").decode().splitlines()
                checks = {line[66:]: line[:64] for line in lines}
                self.assertEqual(set(z.namelist()), {*checks, "SHA256SUMS"})
                for name, checksum in checks.items():
                    self.assertEqual(hashlib.sha256(z.read(name)).hexdigest(), checksum)
                self.assertEqual({Path(n).name for n in checks if n.startswith("outputs/week3/tv1/dev/")},
                                 set(bundle.DEV_FILES))
                self.assertFalse(any("__test" in name or "/test/" in name or name.endswith(".parquet")
                                     for name in checks))
                self.assertEqual(sum(name.startswith("outputs/week1/selections/") and ".seed-" in name
                                     for name in checks), 9)
            costs = tv1.read(output / "calibration/costs.json")
            self.assertEqual((costs["candidates"], costs["manifests"]), (1000, 9))
            self.assertTrue(0 < costs["selection_seconds"] < costs["scoring_seconds"])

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
