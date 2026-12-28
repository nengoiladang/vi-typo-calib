"""CPU tests. All simulated timings and checkpoint fixtures stay in temporary directories."""
import ast
import csv
import hashlib
import importlib.util
import io
import json
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

from eval.src.prompt import load_config
from quant import week3 as w
from scripts import build_tv3_week3 as builder
from vi_typo_calib.data import write_json


class TV3Week3Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.stage = cls.root / "input"
        cls.bundle = cls.root / "bundle.zip"
        builder.build(cls.bundle, cls.stage)
        cls.plan = w.read(cls.stage / w.PLAN_NAME)
        cls.cfg = load_config()
        cls.policy = w.read(w.ROOT / "configs/day14_protocol.json")

    def test_production_inventory_and_week1_exclusion(self):
        with (self.stage/"checkpoints.csv").open(encoding="utf-8") as f:
            rows = {r["code"]: r for r in csv.DictReader(f)}
        self.assertEqual(len(rows), 9)
        self.assertEqual(len({r["weights_sha256"] for r in rows.values()}), 9)
        self.assertEqual(rows["R42"]["checkpoint"], "quant/mixed_random.seed-42/attempt-2/checkpoint")
        cost = w.read(self.stage/"costs.json")
        self.assertEqual(cost["awq_dev_predictions"], 4761)
        self.assertEqual(cost["forecast"]["test_predictions"], 21230)
        self.assertEqual(cost["forecast"]["behavioral_predictions"], 320)
        self.assertEqual(cost["total_tokens"], 9*65536)
        self.assertEqual(cost["week3_benchmark"], "pending_gpu")
        ids = {p["item_id"] for p in self.plan["prompts"]}
        self.assertEqual(len(ids), 20)
        self.assertNotIn("bele-06c09c461e5cb423-2", ids)
        self.assertEqual([q["answer"] for q in w.demo_items(self.plan)], ["D"]*3)

    def test_bundle_is_standalone_and_dev_only(self):
        repo = self.root / "extracted"
        with ZipFile(self.bundle) as z:
            self.assertIsNone(z.testzip())
            for path in z.namelist():
                self.assertFalse(path.endswith((".safetensors", ".parquet", ".jsonl", ".pptx")))
                self.assertNotIn("test", path)
            for line in z.read("SHA256SUMS").decode().splitlines():
                sha, path = line.split("  ", 1)
                self.assertEqual(hashlib.sha256(z.read(path)).hexdigest(), sha)
            z.extractall(repo)
        check = subprocess.run([sys.executable, "-B", "-X", "utf8", "-m", "quant.week3", "--check-only"],
                               cwd=repo, capture_output=True, text=True)
        self.assertEqual(check.returncode, 0, check.stderr)
        self.assertIn("Test locked", check.stdout)
        nb = w.read(w.ROOT / "notebooks/tv3_week3_kaggle.ipynb")
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                source = "".join(cell["source"])
                ast.parse(source)
                self.assertFalse(cell["outputs"])
                self.assertNotIn("--allow_test", source)

    def test_closed_scope_and_incompatible_prompts(self):
        with self.assertRaises(PermissionError):
            w.check_plan(self.plan, self.cfg, dict(self.policy, test_authorized=True))
        bad = deepcopy(self.plan)
        bad["prompts"][0]["split"] = "test"
        with self.assertRaises(ValueError):
            w.check_plan(bad, self.cfg, self.policy)
        with self.assertRaises(ValueError):
            w.check_plan(dict(self.plan, prompts=self.plan["prompts"][::-1]), self.cfg, self.policy)
        with self.assertRaises(ValueError):
            w.check_plan(dict(self.plan, benchmark=dict(w.BENCH, num_runs=1)), self.cfg, self.policy)

    def test_checkpoint_selection(self):
        root = self.root / "kaggle"
        with self.assertRaises(FileNotFoundError):
            w.locate(root, self.plan)
        for code in ("C17", "R17", "S17"):
            ref = self.plan["checkpoints"][code]
            m = w.read(builder.CURRENT / "quant" / f"{ref['method']}.seed-17/run_meta.json")
            write_json(root/code/"run_meta.json", m)
            ck = root/code/"checkpoint"
            ck.mkdir()
            (ck/"model.safetensors").touch()  # locate only, load_model verifies actual bytes
        self.assertEqual(set(w.locate(root, self.plan)), {"C17", "R17", "S17"})
        m["audit"]["trial_run"] = True
        write_json(root/"S17"/"run_meta.json", m)
        with self.assertRaises(ValueError):
            w.locate(root, self.plan)

    def test_kaggle_unpack_zip_and_directory(self):
        import zipfile
        root = self.root / "mount"
        for code in ("C17", "R17", "S17"):
            write_json(root/code/"run_meta.json", {"run_id": self.plan["checkpoints"][code]["run_id"]})
            (root/code/"checkpoint").mkdir()
            (root/code/"checkpoint/model.safetensors").touch()
        folder = root/"expanded"
        with ZipFile(self.bundle) as z:
            z.extractall(folder)
        nb = w.read(w.ROOT / "notebooks/tv3_week3_kaggle.ipynb")
        unpack = next("".join(c["source"]) for c in nb["cells"] if "def unpack(" in "".join(c["source"]))
        for source in [self.bundle, folder]:
            repo = root/("repo-" + source.name)
            repo.mkdir()
            variables = dict(REPO=repo, BUNDLE=source, WEIGHTS=root, Path=Path,
                             hashlib=hashlib, json=json, zipfile=zipfile)
            with patch("builtins.print"):
                exec(compile(unpack, "tv3_week3_kaggle.ipynb", "exec"), variables)
            self.assertEqual(w.read(repo/w.PLAN_NAME), self.plan)
            self.assertEqual((repo/"quant/week3.py").read_bytes(), (w.ROOT/"quant/week3.py").read_bytes())

    def fixture(self, code):
        r = w.identity(self.plan, code)
        calls = []

        def fake_gen(ids, lo, hi):
            calls.append((ids, lo, hi))
            return 0.1, 1.1, lo or 2

        modes = w.measure_modes(fake_gen, [[i] for i in range(20)], r["item_ids"], "cpu")
        self.assertEqual(len(calls), 126)
        self.assertEqual(calls[0:3], calls[3:6])
        for mode in modes.values():
            mode.update(peak_allocated_mb=400, peak_reserved_mb=500)
        demo = [dict(q, config_id=r["config_id"], seed=r["seed"], pred="D", correct=True,
                     truncated=False, prompt_hash=r["prompt_hash"], logp_A=-2., logp_B=-2., logp_C=-2., logp_D=-1.)
                for q in w.demo_items(self.plan)]
        quant = None if code == "F" else dict(quant_method="compressed-tensors", format="pack-quantized")
        return dict(r, modes=modes, load_seconds=1., vram_after_load_mb=300, demo=demo,
                    quantization_config=quant, gpu="fixture", gpu_uuid="fixture-id", gpu_vram_total_mb=1000,
                    libraries={"torch": "test", "transformers": "test"}, python="test", cuda="test",
                    prompt_tokens_sha256=w.TOKEN_DIGEST)

    def test_benchmark_rechecks_samples_gpu_identity_and_demo(self):
        reports = {c: self.fixture(c) for c in w.MODELS}
        rows = list(csv.DictReader(io.StringIO(w.compare(self.plan, reports))))
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[0]["tokens"], "3840")
        self.assertEqual(float(rows[0]["decode_tok_s"]), 63.)
        self.assertEqual(float(rows[0]["ttft_ms"]), 100.)
        for key, value in (("gpu_uuid", "other"), ("trial_run", True), ("synthetic_run", True),
                           ("dtype", "float32"), ("checkpoint_files_sha256", {}), ("demo", [])):
            with self.subTest(key=key), self.assertRaises(ValueError):
                w.compare(self.plan, dict(reports, C17={**reports["C17"], key: value}))
        sample = reports["F"]["modes"]["forced"]["samples"][0]
        for change in (dict(generated=63), dict(total_s=.05), dict(ttft_s=float("nan")), dict(total_s=3)):
            with self.subTest(change=change), patch.dict(sample, change), self.assertRaises(ValueError):
                w.compare(self.plan, reports)

    def test_interruption_resume_and_import(self):
        out = self.root / "session" / "tv3_week3"
        calls = []

        def worker(cmd, **kwargs):
            code = cmd[cmd.index("--worker")+1]
            calls.append(code)
            if calls == ["F", "C17"]:
                return 1
            write_json(out / w.name(code), self.fixture(code))
            return 0

        with patch("builtins.print"), patch.object(w, "ROOT", self.stage), patch.object(w, "locate", return_value={}), \
                patch.object(subprocess, "call", side_effect=worker):
            (self.stage/"SHA256SUMS").touch()
            (self.stage/"packages.txt").touch()
            with self.assertRaises(RuntimeError):
                w.run(self.plan, self.root, out)
            self.assertEqual(w.read(out/"progress.json")["status"], "interrupted")
            w.run(self.plan, self.root, out)
            self.assertEqual(calls, ["F", "C17", "C17", "R17", "S17"])
            z = out.parent / "tv3_week3_benchmark.zip"
            dest = self.root/"verified"
            w.verify_zip(self.plan, z, dest)
            self.assertEqual(len(list(dest.glob("bench__*.json"))), 4)
            path = out / w.name("F")
            write_json(path, dict(w.read(path), load_seconds=999))
            with self.assertRaises(ValueError):
                w.run(self.plan, self.root, out)

    @unittest.skipUnless(importlib.util.find_spec("transformers"), "optional Transformers integration")
    def test_forced_generation_on_tiny_random_qwen_cpu(self):
        import torch
        from transformers import Qwen2Config, Qwen2ForCausalLM
        from eval.src.bench import hf_generate_fn
        with torch.random.fork_rng():
            torch.manual_seed(17)
            cfg = Qwen2Config(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                              num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=80,
                              pad_token_id=0, bos_token_id=1, eos_token_id=2)
            model = Qwen2ForCausalLM(cfg).eval()
            generate = hf_generate_fn(model, SimpleNamespace(pad_token_id=0), "cpu")
            first, total, count = generate([3, 4, 5], 64, 64)
        self.assertEqual(count, 64)
        self.assertTrue(0 < first < total)


if __name__ == "__main__":
    unittest.main()
