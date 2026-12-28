"""Exercise the Kaggle handoff in temporary directories with CPU fixtures, never GPU evidence."""
import ast
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from eval.src import run_eval
from eval.src.week3_protocol import authorize, settings
from quant import week3_eval as w
from scripts import build_tv3_test as builder
from vi_typo_calib.data import file_digest, write_json


class ProductionSweepTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.bundle = cls.root/"test.zip"
        cls.stage = cls.root/"input"
        builder.build(cls.bundle, cls.stage)
        cls.plan = w.read(cls.stage/w.PLAN_NAME)
        cls.policy, cls.cfg = settings(True)

    def test_separate_authorization_and_explicit_flag(self):
        base = w.read(w.ROOT/"configs/day14_protocol.json")
        cfg = w.load_config()
        self.assertFalse(base["test_authorized"])
        self.assertFalse(cfg["evaluation"]["allow_test_eval"])
        self.assertTrue(self.policy["test_authorized"])
        self.assertEqual(self.cfg["evaluation"]["active_split"], "test")
        self.assertTrue(self.cfg["evaluation"]["allow_test_eval"])
        self.assertEqual(self.cfg["scoring"], cfg["scoring"])
        with self.assertRaises(PermissionError):
            settings(False)
        for change in (dict(test_authorized=False), dict(operator=""), dict(confirmed_by=""),
                       dict(recorded_at="2026-12-28"), dict(base_eval_digest="changed"), dict(evaluation={})):
            with self.subTest(change=change), self.assertRaises(PermissionError):
                authorize(base, cfg, {**self.policy["test_decision"], **change}, True)
        args = ["--config", str(self.stage/"eval_test.yaml"), "--config_id", "fp16", "--condition", "clean",
                "--split", "test", "--smoke", "--limit", "2", "--output_dir", str(self.root/"smoke")]
        with self.assertRaises(PermissionError):
            run_eval.main(args)
        smoke = run_eval.main(args+["--allow_test"])
        self.assertTrue(smoke["synthetic_run"])
        with self.assertRaises(ValueError):
            w.check_model(self.plan, "F", smoke)

    def test_kaggle_notebook_and_preflight(self):
        nb = w.read(w.ROOT/"notebooks/tv3_week3_test_kaggle.ipynb")
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                ast.parse("".join(cell["source"]))
                self.assertFalse(cell["outputs"])
        repo = self.root/"repo"
        with ZipFile(self.bundle) as z:
            self.assertIsNone(z.testzip())
            for line in z.read("SHA256SUMS").decode().splitlines():
                sha, name = line.split("  ", 1)
                self.assertEqual(hashlib.sha256(z.read(name)).hexdigest(), sha)
                self.assertFalse(name.endswith((".safetensors", ".pptx")))
            z.extractall(repo)
        result = subprocess.run([sys.executable, "-B", "-X", "utf8", "-m", "quant.week3_eval",
                                 "--allow_test", "--check-only"], cwd=repo, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        counts = w.read(repo/"week3_inputs/preflight.json")
        self.assertEqual((counts["common_ids"], counts["tir_pairs"]), (701, 1412))
        self.assertEqual(counts["test_predictions"], 21230)
        self.assertEqual(counts["behavioral_predictions"], 320)
        self.assertEqual(counts["execution_id"], w.execution_id(self.plan, self.policy))

    def test_9_weights_and_stage_order(self):
        inputs = self.root/"weights"
        with self.assertRaises(FileNotFoundError):
            w.find_weights(inputs, self.plan, "S17")
        for p in (w.ROOT/"eval/results/current/quant").rglob("run_meta.json"):
            dest = inputs/p.relative_to(w.ROOT/"eval/results/current/quant")
            write_json(dest, w.read(p))
            (dest.parent/"checkpoint").mkdir()
            (dest.parent/"checkpoint/model.safetensors").touch()
        for stage, n in zip(w.STAGES, [4, 7, 10]):
            self.assertEqual(len(w.codes(stage)), n)
            mounted = w.find_weights(inputs, self.plan, stage)
            self.assertEqual(set(mounted), set(w.codes(stage))-{"F"})
        self.assertIn("attempt-2", mounted["R42"].parts)
        self.assertEqual(w.codes("S17"), ["F", "C17", "R17", "S17"])
        for code in w.JOBS:
            for kind in w.VARIANTS:
                args = w.arguments(code, kind, mounted.get(code), self.root)
                self.assertIn("--allow_test", args)
                self.assertEqual(args[args.index("--split")+1], "test")
                self.assertEqual("--checkpoint" in args, code != "F")
                self.assertNotIn("--smoke", args)

    def fixture(self, code):
        method, seed = w.JOBS[code]
        ref = self.plan["checkpoints"].get(code, {})
        return dict(config_id=method, seed=seed, calibration_seed=seed or None,
                    quant_run_id=ref.get("run_id"), checkpoint_files_sha256=ref.get("checkpoint_files_sha256"),
                    model_id=self.plan["model"]["model_id"], model_revision=self.plan["model"]["revision"],
                    prompt_hash=self.plan["prompt_hash"], trial_run=False, synthetic_run=False,
                    device=w.DEVICE, gpu="unit-test-fixture", backend="transformers",
                    dtype="bfloat16" if seed else "float16", **self.plan["tokenizer"])

    def test_inv_dir_joint_success_and_rejection(self):
        meta = self.fixture("R17")
        rows = []
        for kind, items in w.behavior_items().items():
            for i, q in enumerate(items):
                ok = i != (0 if kind == "clean" else 1)
                pred = q["answer"] if ok else next(a for a in "ABCD" if a != q["answer"])
                rows.append(dict(q, seed=17, config_id=meta["config_id"], prompt_hash=meta["prompt_hash"],
                                 truncated=False, correct=ok, pred=pred,
                                 **{"logp_"+a: -1 if a == pred else -3 for a in "ABCD"}))
        result = dict(meta, rows=rows, inputs_sha256=file_digest(w.BEHAVIOR))
        scores = w.check_behavior(self.plan, "R17", result)
        self.assertEqual([r["metric"] for r in scores], ["INV", "INV", "DIR"])
        self.assertEqual([r["both_correct"] for r in scores], [18]*3)
        with self.assertRaises(ValueError):
            w.check_behavior(self.plan, "S17", result)
        with self.assertRaises(ValueError):
            w.check_behavior(self.plan, "R17", dict(result, rows=rows[:-1]))
        with self.assertRaises(ValueError):
            w.check_behavior(self.plan, "R17", dict(result, trial_run=True))

    def test_resume_detects_a_modified_slot(self):
        out = self.root/"resume"
        out.mkdir()
        state = dict(completed={}, attempts=[])
        files = w.files_for("F", "clean")
        (out/"per_item").mkdir()
        for name in files:
            (out/name).write_bytes(b"fixture")
        state["completed"]["F.clean"] = {key: file_digest(out/key) for key in files}
        with patch.object(subprocess, "call") as run:
            w.record_step(state, out, "F", "clean", [], self.plan)
            (out/files[0]).write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                w.record_step(state, out, "F", "clean", [], self.plan)
            run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
