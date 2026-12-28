import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from scripts import tv2_week3 as w


class Week3Test(unittest.TestCase):
    def test_replay_checks_offsets_and_text(self):
        row = w.read_jsonl(w.TV2 / "dev.jsonl")[0]
        w.replay(row, 17)
        row["noise_metadata"][w.STRIP]["edits"][0][0] += 1
        with self.assertRaises(ValueError):
            w.replay(row, 17)

    def test_ambiguity_counts_distinct_readings(self):
        forms = w.forms_by_spelling(["Để so sánh", "để", "Vấn đề", "2026"])
        self.assertEqual(forms["de"], {"để", "đề"})
        self.assertEqual(forms["van"], {"vấn"})
        self.assertNotIn("2026", forms)

    def test_lock_precedes_loading_runs(self):
        with patch("eval.src.week3_protocol.DECISION", w.ROOT / "configs/day14_protocol.json"), \
                patch.object(w, "discover_completed_runs") as discover:
            for flag in (False, True):
                with self.assertRaises(PermissionError):
                    w.analyze(Path("unused"), "test", flag)
            discover.assert_not_called()

    def test_reject_wrong_answer_or_duplicate(self):
        frame = pd.read_csv(w.ROOT / "eval/results/stats/pairs__dev.csv", nrows=2)
        w.check_pairs(frame, frame.iloc[::-1])
        with self.assertRaises(ValueError):
            w.check_pairs(frame.assign(noisy_pred="X"), frame)
        with self.assertRaises(ValueError):
            w.check_pairs(frame.iloc[[0, 0]], frame)

    def test_dev_tables(self):
        folder = w.TV2 / "week3"
        report = w.read(folder / "summary.json")
        self.assertEqual(report["split"], "dev")
        self.assertEqual(report["audit"]["version_sha256"], w.file_digest(w.TV2 / "version.json"))
        self.assertEqual(report["audit"]["behavioral"]["inputs"], 80)
        self.assertFalse(report["audit"]["review"]["independent"])
        for kind in w.NOISE_TYPES:
            self.assertEqual(report["audit"]["calibration"][kind]["prefixes"], 1000)
        strip = report["fp16"][w.STRIP]
        self.assertEqual(strip["multiple_forms"]["pairs"] + strip["single_form"]["pairs"], 177)
        self.assertEqual(strip["token_count"]["same"]["pairs"], 88)
        self.assertEqual(strip["token_count"]["same"]["same"], 82)
        pairs = pd.read_csv(w.ROOT / "eval/results/stats/pairs__dev.csv")
        self.assertEqual(len(pairs), report["pairs"])
        keys = ["config_id", "seed", "condition"]
        counts = pd.read_csv(folder / "transitions.csv").set_index(keys, verify_integrity=True)
        self.assertEqual(len(counts), 20)
        for key, frame in pairs.groupby(keys):
            row = counts.loc[key].to_dict()
            self.assertEqual(w.summarize(frame), row)
            self.assertEqual(row["pairs"], row["same"] + row["lost"] + row["gained"] + row["other_wrong"])
            self.assertEqual(row["clean_correct"] - row["noisy_correct"], row["lost"] - row["gained"])
            if key[0] == w.F:
                fp = report["fp16"][key[2]]
                self.assertEqual(row, {k: fp[k] for k in row})
                self.assertAlmostEqual(fp["mean_tir"], frame.tir.mean())
                self.assertAlmostEqual(fp["margin_drop"]["point"], frame.margin_drop.mean())
                self.assertEqual(sum(x["pairs"] for x in fp["token_count"].values()), len(frame))

    def test_notes_cover_only_changed_dev_predictions(self):
        keys = ["condition", "item_id"]
        folder = w.TV2 / "week3"
        changes = pd.read_csv(folder / "changes.csv").set_index(keys, verify_integrity=True)
        notes = pd.read_csv(folder / "observations.csv").set_index(keys, verify_integrity=True)
        pairs = pd.read_csv(w.ROOT / "eval/results/stats/pairs__dev.csv")
        fp = pairs[(pairs.config_id == w.F) & (pairs.clean_pred != pairs.noisy_pred)]
        self.assertEqual(len(changes), 25)
        self.assertEqual(set(notes.index), set(changes.index))
        self.assertTrue(notes.observation.str.len().gt(0).all())
        fields = ["answer", "clean_pred", "noisy_pred", "transition", "tir", "margin_drop"]
        pd.testing.assert_frame_equal(changes[fields].sort_index(), fp.set_index(keys)[fields].sort_index())
        source = {r["question_id"]: r for r in w.read_jsonl(w.TV2 / "dev.jsonl")}
        for (kind, item_id), row in changes.iterrows():
            q = source[item_id]
            self.assertEqual(row.link, q["link"])
            edits = sorted(q["noise_metadata"][kind]["edits"])
            self.assertEqual(row.edit, " | ".join(f"{i}: {a}→{b}" for i, a, b in edits))


if __name__ == "__main__":
    unittest.main()
