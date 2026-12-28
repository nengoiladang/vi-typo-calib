"""TV4 week 3 tests. No network, model download or writes to the production evidence."""
import ast
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import pandas as pd

from eval.scripts import build_tv4_week3 as gpu, tv4_replay as replay, tv4_week3 as cpu
from vi_typo_calib.data import write_json


class Week3TV4(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.temp = Path(tmp.name)
        cls.bundle = cls.temp / gpu.INPUT.name
        gpu.build(cls.bundle, cls.temp / "stage")
        nb = replay.read(cpu.NOTEBOOK)
        cls.code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]

    def test_notebook_and_isolated_input(self):
        for source in self.code:
            ast.parse(source)
        with ZipFile(self.bundle) as z:
            self.assertIsNone(z.testzip())
            self.assertFalse(any("per_item" in n or "predictions" in n or n.endswith(".safetensors")
                                 for n in z.namelist()))
            self.assertEqual(json.loads(z.read(replay.MARKER)), gpu.checkpoint_identity())
            z.extractall(self.temp / "unpacked")
        # Run the actual setup with both forms of a private Kaggle Dataset.
        for folder in (False, True):
            root = self.temp / ("folder_input" if folder else "zip_input")
            root.mkdir()
            if folder:
                shutil.copytree(self.temp / "unpacked", root / "dataset")
            else:
                shutil.copyfile(self.bundle, root / self.bundle.name)
            model = root / "tv3_week2/quant/mixed_sensitive.seed-17"
            (model / "checkpoint").mkdir(parents=True)
            (model / "checkpoint/model.safetensors").touch()
            shutil.copyfile(gpu.S17, model / "run_meta.json")
            setup = self.code[0].replace("/kaggle/input", root.as_posix()).replace(
                "/kaggle/temp", (self.temp / "working").as_posix())
            setup += '\nassert S17.name == "mixed_sensitive.seed-17"\n'
            setup += 'subprocess.run([sys.executable,"-B","eval/scripts/tv4_replay.py","--check"],cwd=REPO,check=True)'
            subprocess.run([sys.executable, "-B", "-X", "utf8", "-c", setup], check=True)
        self.assertIn("--inputs", self.code[-1])
        self.assertNotIn("--resume", (gpu.ROOT / "eval/scripts/tv4_replay.py").read_text(encoding="utf-8"))

    def test_finds_only_one_valid_s17(self):
        base = self.temp / "weights"
        ref = gpu.checkpoint_identity()
        with self.assertRaises(FileNotFoundError):
            replay.locate(base, ref)
        path = base / "s17"
        (path / "checkpoint").mkdir(parents=True)
        (path / "checkpoint/model.safetensors").touch()
        meta = replay.read(gpu.S17)
        write_json(path / "run_meta.json", dict(meta, manifest_sha256="different"))
        with self.assertRaisesRegex(ValueError, "metadata"):
            replay.locate(base, ref)
        write_json(path / "run_meta.json", meta)
        self.assertEqual(replay.locate(base, ref), path / "checkpoint")
        shutil.copytree(path, base / "s17-duplicate")
        with self.assertRaises(FileNotFoundError):
            replay.locate(base, ref)

    def test_reject_incomplete_replay(self):
        bad = self.temp / "incomplete.zip"
        with ZipFile(bad, "w") as z:
            z.writestr("../session.json", "{}")
        with patch.object(gpu, "WORK", self.temp / "verify"):
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                gpu.verify(bad, self.temp, self.bundle)

    def test_transitions_must_partition_changes(self):
        stats = {"paired": {"by_error": {"swap_adjacent": {"n_pairs": 703, "runs": {"fp16.0": dict(
            correct_to_wrong=26, wrong_to_correct=3, wrong_to_other_wrong=17, changed=45)}}}}}
        with self.assertRaisesRegex(ValueError, "transition"):
            cpu.paired_table(stats, pd.DataFrame())

    def test_full_score_comparison_when_local_raw_evidence_is_available(self):
        folder = self.temp / "comparison"
        reference = self.temp / "reference"
        src = cpu.build_tv3_test.BASE / "tv3_week3_test.zip"
        if not src.exists():
            self.skipTest("Private TV3 ZIP not mounted")
        reference.mkdir()
        with ZipFile(src) as z:
            for name in replay.FILES:
                (reference / name).write_bytes(z.read("per_item/" + name))
        with self.assertRaisesRegex(ValueError, "Not a new"):
            gpu.compare(reference, reference)
        # Fixture only. Shift the timestamps to exercise the score comparison without exporting a replay.
        shutil.copytree(reference, folder)
        for path in folder.glob("*.meta.json"):
            m = replay.read(path)
            write_json(path, dict(m, started_at_utc="2099-01-01T00:00:00+00:00",
                                  finished_at_utc="2099-01-01T00:10:00+00:00"))
        report = gpu.compare(folder, reference)
        self.assertEqual(sum(r["n_logp_compared"] for r in report["runs"]), 8492)
        self.assertEqual(sum(r["n_reloaded_items"] for r in report["runs"]), 2123)
        key = replay.KEYS["clean"]
        meta = folder / (key + ".meta.json")
        write_json(meta, dict(replay.read(meta), resumed_rows=1))
        with self.assertRaisesRegex(ValueError, "resumed_rows"):
            gpu.compare(folder, reference)
