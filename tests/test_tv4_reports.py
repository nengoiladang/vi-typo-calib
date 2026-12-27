"""CPU checks on the reviewed dev evidence. The Week 1 source-only bundle omits this dataset."""
import ast
from copy import deepcopy
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from eval.scripts import reload_tv4, review_tv3
from eval.src.prompt import load_config
from eval.src.week2_quality import build_quality_report, tv3_handoffs
from vi_typo_calib.data import file_digest

CURRENT = review_tv3.CURRENT
ROOT = review_tv3.ROOT


def read(path):
    return json.loads(path.read_bytes())


class NotebookTests(unittest.TestCase):
    def test_reload_notebook_has_no_saved_run_and_compiles(self):
        book = read(ROOT / "eval/notebooks/tv4_week2_reload.ipynb")
        for cell in book["cells"]:
            if cell["cell_type"] == "code":
                self.assertEqual(cell["outputs"], [])
                ast.parse("".join(cell["source"]))


@unittest.skipUnless((CURRENT / "review.json").is_file(), "Requires reviewed production dev results")
class ReviewedDevTests(unittest.TestCase):
    def test_restored_backend_identity_is_bound_to_each_checkpoint(self):
        cfg = load_config()
        code = read(CURRENT / "review.json")["original_evaluator_sha256"]
        refs = tv3_handoffs(CURRENT, [17, 42, 2026])
        self.assertEqual(len(refs), 9)
        self.assertEqual(refs["mixed_random", 42][0].parent.name, "attempt-2")
        for path in (CURRENT / "per_item").glob("*.meta.json"):
            m = read(path)
            if m["config_id"] == "fp16":
                continue
            q = refs[m["config_id"], m["seed"]][1]
            raw = {k: v for k, v in m.items() if k not in m["recovered_from_execution_sha256"]}
            self.assertEqual(review_tv3.recover_backend(raw, q, cfg, code), m)
            bad = deepcopy(q)
            bad["checkpoint_files_sha256"]["model.safetensors"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "execution_sha256"):
                review_tv3.recover_backend(raw, bad, cfg, code)

    def test_ct08_recomputed_and_checked_against_vectors(self):
        ct = read(CURRENT / "ct08_all.json")
        pf = read(CURRENT / "preflight.json")
        review_tv3.verify_ct08(ct, pf, load_config())
        ct["comparisons"][0]["delta"] += .0001
        with self.assertRaisesRegex(ValueError, "cosine"):
            review_tv3.verify_ct08(ct, pf, load_config())

    def test_reports_alone_cannot_certify_a_reload(self):
        with self.assertRaisesRegex(FileNotFoundError, "S17"):
            reload_tv4.find_checkpoints(CURRENT, load_config())

    def test_s17_replay_matches_the_same_56_items_and_all_checkpoint_hashes(self):
        folder = reload_tv4.DEST
        receipt = read(folder / "import.json")
        verified = reload_tv4.validate_replay(folder)
        self.assertEqual(verified, receipt["verification"])
        run, = verified["runs"]
        self.assertEqual((run["n_reloaded_items"], run["n_passages"], run["n_logp_compared"]), (56, 32, 224))
        self.assertEqual((run["n_correct"], run["pred_changed"], run["max_abs_dlogp"]), (34, 0, 0.0))
        self.assertEqual(receipt["reference_jsonl_sha256"], file_digest(CURRENT / "per_item" / reload_tv4.FILES[1]))
        for name, sha in receipt["files_sha256"].items():
            self.assertEqual(file_digest(folder / name), sha)
        self.assertEqual(receipt["checkpoint_sets_matched"], 9)
        self.assertEqual(receipt["checkpoint_files_matched"], 81)
        meta = read(folder / reload_tv4.FILES[0])
        self.assertEqual(reload_tv4.verify_execution(meta), receipt["evaluator_sha256"])
        with self.assertRaisesRegex(ValueError, "execution digest"):
            reload_tv4.verify_execution(dict(meta, checkpoint_path="/wrong/checkpoint"))

    def test_reload_refuses_mismatched_csv_and_tampered_checkpoint_audit(self):
        cfg = load_config()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "reload_check"
            shutil.copytree(reload_tv4.DEST, folder)
            meta_path, _, csv_path, audit_path = [folder / f for f in reload_tv4.FILES]
            csv_path.write_bytes(csv_path.read_bytes().replace(b"clean", b"wrong", 1))
            meta_path.write_text(json.dumps(dict(read(meta_path), csv_sha256=file_digest(csv_path))), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "CSV and JSONL"):
                reload_tv4.validate_replay(folder)
            for path in (meta_path, csv_path):
                shutil.copyfile(reload_tv4.DEST / path.name, path)
            audit = read(audit_path)
            audit[read(meta_path)["quant_run_id"]]["model.safetensors"] = "0" * 64
            audit_path.write_text(json.dumps(audit), encoding="utf-8")
            rep = build_quality_report(CURRENT / "per_item", ROOT / cfg["data"]["parquet"], cfg,
                                       quant_dir=CURRENT, reload_dir=folder)
            self.assertFalse(rep["reload_verification"]["all_ok"])
            self.assertFalse(rep["reload_verification"]["checkpoint_audit"]["ok"])

    def test_independent_gain_and_provenance(self):
        stats = read(CURRENT.parent / "stats/bootstrap__dev.json")
        tv1 = read(CURRENT / "rs_dev.json")
        self.assertEqual(stats["n_runs_loaded"], 30)
        self.assertFalse(stats["synthetic_run"] or stats["contains_trial_runs"])
        self.assertTrue(stats["parquet_sha_matches"])
        g = stats["paired"]["G"]
        self.assertAlmostEqual(g["point"], tv1["G"], places=14)
        for seed, val in g["per_seed"].items():
            self.assertAlmostEqual(val, tv1["by_seed"][seed]["G"], places=14)
        figures = read(CURRENT.parent / "figures/figure_manifest__dev.json")
        for name, sha in figures["source_files_sha256"].items():
            self.assertEqual(file_digest(ROOT / name), sha)
        for row in figures["figures"].values():
            self.assertEqual(file_digest(ROOT / row["path"]), row["sha256"])
