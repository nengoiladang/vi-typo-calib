"""Verify the accepted TV2 release and the Day 14 evaluation protocol."""
import json
import unittest
from pathlib import Path

from eval.src.paired_metrics import BOOT_SEED, N_BOOT
from eval.src.prompt import compute_prompt_hash, load_config
from vi_typo_calib.data import NOISE_TYPES, digest, file_digest, read_jsonl
from vi_typo_calib.review import compare_reviews, release_manifest, review_status

ROOT = Path(__file__).resolve().parents[1]
TV2 = ROOT / "data/tv2"
POLICY = json.loads((ROOT / "configs/day14_protocol.json").read_text(encoding="utf-8"))


class Day14ProtocolTests(unittest.TestCase):
    def test_protocol_matches_release_and_scorer(self):
        cfg = load_config()
        methods = json.loads((ROOT / "configs/tv1_week2.json").read_text(encoding="utf-8"))
        self.assertEqual(POLICY["tv2_version_sha256"], file_digest(TV2 / "version.json"))
        self.assertEqual(POLICY["tv1_protocol_digest"], digest(methods))
        self.assertEqual(POLICY["model_id"], cfg["model"]["model_id"])
        self.assertEqual(POLICY["revision"], cfg["model"]["revision"])
        self.assertEqual(POLICY["seeds"], cfg["evaluation"]["seeds"])
        self.assertEqual(POLICY["prompt_version"], cfg["prompt"]["prompt_version"])
        self.assertEqual(POLICY["prompt_hash"], compute_prompt_hash(cfg))
        self.assertEqual(POLICY["logprob_dtype"], cfg["scoring"]["logprob_dtype"])
        self.assertEqual(POLICY["tie_priority"], cfg["scoring"]["labels"])
        self.assertEqual(POLICY["hypotheses"], list(methods["hypotheses"]))
        self.assertEqual(POLICY["primary_metric"], methods["primary_metric"])
        self.assertEqual(POLICY["secondary_metrics"], ["B_T", "TIR", "gold_margin", "CT08"])
        self.assertEqual(POLICY["bootstrap"], dict(method="paired_cluster_bootstrap_by_passage_id",
                                                  n_boot=N_BOOT, seed=BOOT_SEED, percentiles=[2.5, 97.5]))
        self.assertFalse(POLICY["test_authorized"])
        self.assertFalse(cfg["evaluation"]["allow_test_eval"])
        self.assertEqual(cfg["evaluation"]["active_split"], "dev")

    def test_inv_dir_is_separate(self):
        plan = POLICY["behavioral"]
        path = TV2 / "week2/behavioral_inputs.jsonl"
        self.assertTrue(plan["planned"])
        self.assertFalse(plan["include_in_G"])
        self.assertEqual(plan["models"], ["F", "C17", "R17", "S17"])
        self.assertEqual(file_digest(path), plan["inputs_sha256"])
        self.assertEqual(len(read_jsonl(path)), plan["inputs"])
        self.assertEqual(plan["inputs"] * len(plan["models"]), 320)

    def test_existing_adjudication_is_final_for_this_release(self):
        review = POLICY["review"]
        version = json.loads((TV2 / "version.json").read_text(encoding="utf-8"))
        record = ROOT / review["shared_source_record"]
        self.assertEqual(record, TV2 / "adjudication.json")
        decisions = json.loads(record.read_text(encoding="utf-8"))
        self.assertEqual(review["status"], "accepted_existing_adjudication")
        self.assertFalse(review["historical_sheets_independent"])
        self.assertFalse(review["additional_independent_review_required"])
        self.assertEqual(review["release_date"], version["release_date"])
        self.assertEqual(version["reviewers"]["tv1"], [decisions["adjudicator"].replace(" ", "-")])
        self.assertEqual(version["status"], "frozen")
        for name in ("review_tv1.csv", "review_tv2.csv", "adjudication.json", "active_manifest.jsonl"):
            self.assertEqual(file_digest(TV2 / name), version["sha256"][name])
        self.assertEqual(len(release_manifest(TV2, version)), 888)
        comparison = compare_reviews(TV2)
        self.assertEqual(comparison["unresolved_pairs"], 0)
        self.assertEqual(comparison["agreement"]["all"]["same"], review["matching_decisions_before_adjudication"])
        for kind in NOISE_TYPES:
            self.assertEqual(comparison["agreement"][kind]["pairs"], review["pairs_per_noise_type"])
        self.assertEqual(review_status(TV2)["adjudicated"], review["adjudicated"])
