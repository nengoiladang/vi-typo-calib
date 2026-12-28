import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import pandas as pd

from scripts import close_week3 as release
from scripts.build_tv1_week3 import KAGGLE_CRLF, read, write_archive
from vi_typo_calib.data import file_digest


class ReleaseTests(unittest.TestCase):
    def test_explicit_test_permission_before_io(self):
        with patch.object(release, "cross_check") as verify:
            with self.assertRaises(PermissionError):
                release.main(False)
            verify.assert_not_called()

    def test_archive_does_not_depend_on_checkout_eol(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            source, trace = p / "src", p / "trace"
            trace.write_bytes(b"raw\r\n\x00\xff\n")
            files = {k: source for k in (*KAGGLE_CRLF, "eval/src/paired_metrics.py", "configs/week3_test.json")}
            files.update({"outputs/log.jsonl": trace, "eval/data/a.parquet": trace, "data/tv2/a.csv": trace})
            for kaggle in (True, False):
                for style, newline in (("lf", b"\n"), ("crlf", b"\r\n")):
                    source.write_bytes(b"a" + newline + b"b")
                    write_archive(p / style, files, kaggle_input=kaggle)
                self.assertEqual((p / "lf").read_bytes(), (p / "crlf").read_bytes())
                with ZipFile(p / "lf") as z:
                    for line in z.read("SHA256SUMS").decode().splitlines():
                        checksum, name = line.split("  ", 1)
                        data = z.read(name)
                        self.assertEqual(hashlib.sha256(data).hexdigest(), checksum)
                        if files[name] == trace:
                            self.assertEqual(data, trace.read_bytes())
                        else:
                            self.assertEqual(data, b"a\r\nb" if kaggle and name in KAGGLE_CRLF else b"a\nb")

    def test_rebuilt_inputs_match_recorded_archives(self):
        summary = read(release.RESULTS / "summary.json")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for build, expected in (
                (release.tv3.build, summary["source_sha256"][release.tv3.DEST.name]),
                (release.gpu.build, summary["replay_input_sha256"]),
            ):
                bundle = root / "input.zip"
                build(bundle, root / expected[:8])
                self.assertEqual(file_digest(bundle), expected)

    def test_notes_must_match_both_keys_and_source(self):
        notes = pd.read_csv(release.TWO / "test_observations.csv")
        changes = notes.drop(columns=["observation", "source_caveat"]).assign(transition="wrong_to_other_wrong")
        result = release.check_notes(changes, notes.iloc[::-1])
        self.assertEqual((len(result), result.item_id.nunique(), result.source_caveat.sum()), (96, 80, 17))
        for bad in (notes.iloc[1:], pd.concat([notes, notes.iloc[:1]]),
                    notes.assign(edit="wrong"), notes.assign(link="wrong"), notes.assign(observation=" ")):
            with self.assertRaises(ValueError):
                release.check_notes(changes, bad)

    def test_no_missing_or_reversed_hypotheses(self):
        effects = pd.read_csv(release.RESULTS / "effects.csv")
        statements = pd.read_csv(release.ONE / "hypotheses.csv")
        self.assertEqual(len(release.conclusions(effects, statements)), 6)
        for bad in (statements.iloc[:-1], statements.assign(evidence="supports")):
            with self.assertRaises(ValueError):
                release.conclusions(effects, bad)
