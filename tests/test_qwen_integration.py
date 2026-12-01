"""Actual Transformers Qwen2 forward/loss contract; tiny RANDOM model, no download."""

import importlib.util
import unittest

import torch

from vi_typo_calib.scoring import continuation_nll, make_batch


@unittest.skipUnless(importlib.util.find_spec("transformers"), "Optional Transformers dependency is not installed")
class QwenIntegrationTests(unittest.TestCase):
    def test_fp16_ragged_batch_matches_huggingface_masked_loss(self):
        from transformers import Qwen2Config, Qwen2ForCausalLM

        with torch.random.fork_rng():
            torch.manual_seed(17)
            config = Qwen2Config(vocab_size=32, hidden_size=16, intermediate_size=32,
                                 num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                                 max_position_embeddings=64, attention_dropout=0.0,
                                 pad_token_id=0, bos_token_id=1, eos_token_id=2)
            config._attn_implementation = "eager"
            model = Qwen2ForCausalLM(config).half().eval()
        pairs = [([3, 4, 5], [11, 12, 13]), ([3, 6], [11, 12, 13])]
        batch, labels = make_batch(pairs, 0)
        with torch.inference_mode():
            output = model(**batch, labels=labels, use_cache=False)
            ours, counts = continuation_nll(output.logits, labels)
            self.assertEqual(counts.tolist(), [3, 3])
            self.assertAlmostEqual(ours.mean().item(), output.loss.item(), places=5)
            for index, pair in enumerate(pairs):
                single, mask = make_batch([pair], 0)
                reference = model(**single, labels=mask, use_cache=False).loss
                self.assertAlmostEqual(ours[index].item(), reference.item(), places=4)


if __name__ == "__main__":
    unittest.main()
