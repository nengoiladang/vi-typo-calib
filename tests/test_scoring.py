import copy
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from vi_typo_calib.data import digest, load_config, prepare_candidate, read_jsonl, validate_candidates
from vi_typo_calib.scoring import (continuation_nll, load_score_run, make_batch,
                                  score_candidate, score_to_directory)
from vi_typo_calib.smoke import make_smoke_backend

ROOT = Path(__file__).resolve().parents[1]


class MaskTests(unittest.TestCase):
    def test_causal_shift_first_target_and_per_example_mean(self):
        inputs, labels = make_batch([([1, 2], [0, 1]), ([2], [1])], 0)
        self.assertEqual(labels.tolist(), [[-100, -100, 0, 1], [-100, 1, -100, -100]])
        self.assertEqual(inputs["attention_mask"].tolist(), [[1, 1, 1, 1], [1, 1, 0, 0]])
        logits = torch.zeros(2, 4, 3)
        logits[0, 1] = torch.tensor([math.log(2), 0, 0])
        logits[0, 2] = torch.tensor([0, math.log(3), 0])
        logits[1, 0] = torch.tensor([0, math.log(4), 0])
        means, counts = continuation_nll(logits, labels)
        self.assertEqual(counts.tolist(), [2, 1])
        self.assertAlmostEqual(means[0].item(), (-math.log(0.5) - math.log(0.6)) / 2, places=6)
        self.assertAlmostEqual(means[1].item(), -math.log(4 / 6), places=6)

    def test_prefix_padding_and_last_logit_do_not_enter_loss(self):
        _, labels = make_batch([([1, 2], [0, 1]), ([2], [1])], 0)
        logits = torch.zeros(2, 4, 3)
        before, _ = continuation_nll(logits, labels)
        logits[0, 0] = torch.tensor([1000, -1000, 0])
        logits[0, 3] = torch.tensor([-1000, 0, 1000])
        logits[1, 1:] = torch.tensor([1000, -1000, 0])
        after, _ = continuation_nll(logits, labels)
        torch.testing.assert_close(before, after, rtol=0, atol=0)

    def test_empty_target_and_nonfinite_fail(self):
        with self.assertRaises(ValueError):
            make_batch([([1], [])], 0)
        with self.assertRaises(ValueError):
            continuation_nll(torch.zeros(1, 2, 3), torch.full((1, 2), -100))
        with self.assertRaises(ValueError):
            continuation_nll(torch.full((1, 2, 3), float("nan")), torch.tensor([[-100, 1]]))

    def test_loss_accumulation_is_float32_with_fp16_logits(self):
        _, labels = make_batch([([1], [2, 1])], 0)
        means, _ = continuation_nll(torch.zeros(1, 3, 3, dtype=torch.float16), labels)
        self.assertEqual(means.dtype, torch.float32)
        self.assertAlmostEqual(means.item(), math.log(3), places=6)


class CandidateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = read_jsonl(ROOT / "examples/candidates20.jsonl")
        cls.config = load_config(ROOT / "configs/tv1_week1.json")
        cls.tokenizer, cls.model, cls.model_metadata = make_smoke_backend(cls.rows)

    def test_twenty_rows_and_same_target_ids_even_with_different_prefix_lengths(self):
        validate_candidates(self.rows)
        self.assertEqual(len(self.rows), 20)
        for row in self.rows:
            prepared = prepare_candidate(row, self.tokenizer, self.config)
            self.assertEqual(len(prepared["target_ids"]), 64)
            for variant, ids in prepared["token_ids"].items():
                self.assertEqual(ids[prepared["prefix_lengths"][variant]:], prepared["target_ids"])

    def test_continuation_is_tokenized_once_and_never_jointly(self):
        calls = []
        base = self.tokenizer
        class Spy:
            all_special_ids = []
            def encode(self, text, add_special_tokens=False):
                calls.append(text)
                return base.encode(text, add_special_tokens=add_special_tokens)
        row = copy.deepcopy(self.rows[0])
        row["noisy_prefixes"]["swap_adjacent"] += " thêm"
        prepare_candidate(row, Spy(), self.config)
        self.assertEqual(calls.count(row["continuation"]), 1)
        self.assertEqual(len(calls), 4)
        self.assertNotIn(row["clean_prefix"] + row["continuation"], calls)

    def test_truncation_guards(self):
        row = copy.deepcopy(self.rows[0])
        row["clean_prefix"] *= 4
        with self.assertRaisesRegex(ValueError, "exceeds"):
            prepare_candidate(row, self.tokenizer, self.config)
        row = copy.deepcopy(self.rows[0])
        row["continuation"] = "ngắn"
        with self.assertRaisesRegex(ValueError, "need 64"):
            prepare_candidate(row, self.tokenizer, self.config)

    def test_duplicates_test_split_exclusions_and_noop_rejected(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            validate_candidates([self.rows[0], self.rows[0]])
        row = copy.deepcopy(self.rows[0])
        row["split"] = "test"
        with self.assertRaisesRegex(ValueError, "never dev/test"):
            validate_candidates([row])
        with self.assertRaisesRegex(ValueError, "overlaps"):
            validate_candidates(self.rows, {self.rows[0]["document_id"]})
        row = copy.deepcopy(self.rows[0])
        row["noisy_prefixes"]["swap_adjacent"] = row["clean_prefix"]
        with self.assertRaisesRegex(ValueError, "does not change"):
            validate_candidates([row])

    def test_identical_prefix_has_zero_sensitivity(self):
        item = prepare_candidate(self.rows[0], self.tokenizer, self.config)
        for variant in ("strip_diacritics", "swap_adjacent"):
            item["token_ids"][variant] = item["token_ids"]["clean"][:]
            item["prefix_lengths"][variant] = item["prefix_lengths"]["clean"]
        result = score_candidate(item, self.model, 0, 1, "cpu")
        self.assertEqual(result["sensitivity"], {"strip_diacritics": 0.0, "swap_adjacent": 0.0})

    def test_batched_matches_unbatched_for_ragged_prefixes(self):
        row = copy.deepcopy(self.rows[0])
        row["noisy_prefixes"]["swap_adjacent"] += " thêm"
        item = prepare_candidate(row, self.tokenizer, self.config)
        a = score_candidate(item, self.model, 0, 1, "cpu")
        b = score_candidate(item, self.model, 0, 3, "cpu")
        for key in a["losses"]:
            self.assertAlmostEqual(a["losses"][key], b["losses"][key], places=5)

    def test_interruption_resume_and_integrity(self):
        calls = 0
        base_model = self.model
        class Interrupted(torch.nn.Module):
            def forward(self, **kwargs):
                nonlocal calls
                calls += 1
                if calls > 3:
                    raise RuntimeError("simulated session loss")
                return base_model(**kwargs)
        test_root = ROOT / "outputs" / "test-tmp"
        test_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=test_root) as temporary:
            self.assertTrue(Path(temporary).resolve().is_relative_to(test_root.resolve()))
            options = dict(input_sha256=digest(self.rows[:2]))
            with self.assertRaisesRegex(RuntimeError, "session loss"):
                score_to_directory(self.rows[:2], self.tokenizer, Interrupted(), self.model_metadata,
                                   self.config, temporary, **options)
            self.assertEqual(len(read_jsonl(Path(temporary) / "scores.jsonl")), 1)
            with self.assertRaisesRegex(ValueError, "incomplete"):
                load_score_run(temporary)
            metadata = score_to_directory(self.rows[:2], self.tokenizer, self.model, self.model_metadata,
                                          self.config, temporary, resume=True, **options)
            self.assertEqual(metadata["scored_candidates"], 2)
            self.assertEqual(len(load_score_run(temporary)[1]), 2)
            again = score_to_directory(self.rows[:2], self.tokenizer, self.model, self.model_metadata,
                                       self.config, temporary, resume=True, **options)
            self.assertEqual(again, metadata)
            changed = {**self.config, "continuation_tokens": 63}
            with self.assertRaisesRegex(ValueError, "changed"):
                score_to_directory(self.rows[:2], self.tokenizer, self.model, self.model_metadata,
                                   changed, temporary, resume=True, **options)
            with (Path(temporary) / "scores.jsonl").open("a", encoding="utf-8") as stream:
                stream.write("\n")
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_score_run(temporary)


if __name__ == "__main__":
    unittest.main()
