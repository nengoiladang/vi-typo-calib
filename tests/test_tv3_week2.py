"""CPU coverage for the week 2 handoff, fail-closed dev gate and CT08 masks."""
import ast
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import torch

from quant import week2 as w
from quant.ct08 import capture, cosine, question_tokens
from vi_typo_calib.data import digest, read_jsonl, write_json
from vi_typo_calib.review import compare_reviews, review_status


class Week2DataTests(unittest.TestCase):
    def test_release_and_balanced_behavior(self):
        r = review_status(w.DATA)
        self.assertTrue(r["review_complete"])
        self.assertEqual(r["adjudicated"], {"keep": 87, "exclude": 13})
        self.assertEqual(compare_reviews(w.DATA)["agreement"]["all"]["same"], 90)
        log = w.read_json(w.DATA / "adjudication.json")
        self.assertEqual(set(log["disagreement_reasons"]), set(r["disagreements"]))
        self.assertEqual(len(log["exclude_questions"]), 12)
        self.assertEqual(len(log["exclude_pairs"]), 2)
        self.assertFalse(w.load_config()["evaluation"]["allow_test_eval"])
        rows = read_jsonl(w.DATA / "week2/behavioral_inputs.jsonl")
        self.assertEqual(len(rows), 80)
        for kind in (*w.VARIANTS, "directional"):
            self.assertEqual(Counter(x["answer"] for x in rows if x["condition"] == kind),
                             dict.fromkeys("ABCD", 5))

    def test_estimate_excludes_completed_runs(self):
        report = dict(manifests={tag: {"selected_sequences": 160} for tag in w.ORDER},
                      dev=dict(clean=177, strip=177, swap=175), test_counts_only=dict(a=711,b=709,c=703),
                      trial_estimate=dict(estimated_eval_hours=4, seconds_per_sequence=10,
                                          overhead_seconds_per_run=10, benchmark_minutes_total=20))
        run = dict(dev_seconds=60, sequences=160, quant_seconds=320, other_seconds=40)
        info = w.forecast(report, [run]*3)
        self.assertEqual(info["test_predictions"], 21230)
        self.assertEqual(info["pending_dev_rows"], 6*529)
        self.assertEqual(info["awq_hours"], .6)
        self.assertEqual(w.forecast(report, [run]*9)["pending_checkpoints"], 0)

    def test_notebook_is_python_and_dev_only(self):
        nb = json.loads((w.ROOT / "notebooks/tv3_week2_kaggle.ipynb").read_bytes())
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                ast.parse("".join(cell["source"]))
                self.assertEqual(cell["outputs"], [])
                self.assertNotIn("--allow_test", "".join(cell["source"]))


class Week2GateTests(unittest.TestCase):
    def test_partial_attempt_preserved_and_completed_reused(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            job = dict(run_name="mixed_random.seed-17", code="R17", manifest="unused")
            base = out / "quant" / job["run_name"]
            write_json(base/"run_meta.json", dict(status="interrupted"))
            with patch.object(w, "execute") as execute, patch.object(w, "verify_run"):
                folder, _ = w.quantize(out, job)
                self.assertEqual(folder, base/"attempt-2")
                self.assertEqual(execute.call_count, 1)
                write_json(folder/"run_meta.json", dict(status="complete"))
                self.assertEqual(w.quantize(out, job)[0], folder)
                self.assertEqual(execute.call_count, 1)

    def test_reject_changed_identity_and_nonfinite_reload(self):
        identity = {"seed": 17, "selected_useful_tokens": 65536}
        job = dict(identity=identity, audit={"trial_run": False})
        meta = dict(**identity, device="cuda:0", status="complete", run_id=digest(identity),
                    audit=job["audit"], reload_verification=dict(reload_verified=True,
                    finite_logits=False, compressed_w4a16_verified=True))
        with patch.object(w, "read_json", return_value=meta):
            with self.assertRaises(ValueError):
                w.verify_run(Path("."), job)
            meta["reload_verification"]["finite_logits"] = True
            meta["seed"] = 42
            with self.assertRaises(ValueError):
                w.verify_run(Path("."), job)

    def test_bad_seed17_qa_cannot_start_seed42(self):
        jobs = [dict(code=name, seed=17 if i<3 else 42, run_name=name)
                for i, name in enumerate(w.ORDER[:4])]
        record = dict(gpu="fake", run_id="fake", manifest_sha256="a", selected_sequences=160,
                      selected_useful_tokens=65536, quantization_seconds=3, non_quantization_seconds=1,
                      peak_vram_allocated_mb=2, checkpoint_size_mb=1,
                      reload_verification=dict(reload_peak_vram_allocated_mb=3, parameter_dtypes=["bfloat16"]))
        report = dict(data_sha256="d", protocol_digest="p", prompt_hash="q")
        with tempfile.TemporaryDirectory() as tmp, patch.object(w, "preflight", return_value=(jobs, report)), \
                patch.object(w, "forecast", return_value={}), patch("torch.cuda.is_available", return_value=True), \
                patch("torch.cuda.get_device_name", return_value="fake"), patch.object(w,"quantize",
                return_value=(Path(tmp), record)) as quant, patch.object(w, "evaluate",
                return_value=(Path(tmp), {"runs": []})), patch.object(w, "collect", side_effect=ValueError("dev QA")):
            with self.assertRaisesRegex(ValueError, "dev QA"):
                w.run(Path(tmp), Path(tmp), "C42")
            self.assertEqual(quant.call_count, 3)
            self.assertEqual(w.read_json(Path(tmp)/"progress_manifest.json")["status"], "interrupted")

    def test_light_archive_excludes_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            write_json(d/"progress_manifest.json", {})
            write_json(d/"quant/job/checkpoint/config.json", {})
            (d/"quant/job/checkpoint/model.safetensors").touch()
            w.export_reports(d)
            with ZipFile(d/"tv3_week2_reports.zip") as z:
                self.assertEqual(z.namelist(), ["progress_manifest.json"])


class ActivationTests(unittest.TestCase):
    def test_only_question_even_if_repeated(self):
        class Toy:
            all_special_ids = []
            def __call__(self, x, **kwargs):
                return {"input_ids": list(range(len(x))), "offset_mapping": [(i, i+1) for i in range(len(x))]}
        with patch("quant.ct08.render_prompt", side_effect=lambda row, *_: "abcd|"+row["question"]+"|abcd"):
            _, mask = question_tokens({"question":"abcd"}, Toy(), {"model":{"max_input_tokens":30}})
            self.assertEqual([i for i,m in enumerate(mask) if m], [5,6,7,8])

    def test_hook_absolute_mean_and_cleanup(self):
        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = torch.nn.Identity()
            def get_submodule(self, name):
                self.requested = name
                return self.proj
            def model(self, input_ids, use_cache):
                return self.proj(torch.stack((input_ids.float(), -input_ids.float()), dim=-1))
        model = Tiny()
        m, stats = capture(model,[14],[([1,20,5],[True,False,True]),([6],[True])],"cpu",width=2)
        self.assertEqual(m[14].tolist(), [4.,4.])
        self.assertEqual(stats["selected_tokens"],3)
        self.assertEqual(model.requested, "model.layers.14.self_attn.q_proj")
        self.assertAlmostEqual(cosine(m[14],m[14]),1.)
        self.assertIsNone(cosine(m[14],m[14]*0))
        self.assertFalse(model.proj._forward_pre_hooks)
        with self.assertRaises(ValueError):
            capture(model,[14],[([1],[True])],"cpu",width=3)
        self.assertFalse(model.proj._forward_pre_hooks)
