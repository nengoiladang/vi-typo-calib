"""Toy tokenizer + untrained causal LM for CPU plumbing tests ONLY. Not Qwen; never a result."""

from __future__ import annotations

from types import SimpleNamespace

import torch


def make_smoke_backend(items: list[dict], cfg: dict):
    chars = set("ABCD \n<|im_start|>assistantsystemuserim_end")
    chars.update(cfg["prompt"]["system_prompt"])
    chars.update(cfg["prompt"]["user_template"])
    for it in items:
        for key in ("passage", "question", "choice_A", "choice_B", "choice_C", "choice_D"):
            chars.update(str(it[key]))
    vocab = {c: i + 1 for i, c in enumerate(sorted(chars))}
    inverse = {i: c for c, i in vocab.items()}
    template = "SMOKE-CHATML"

    class ToyTokenizer:
        pad_token_id = 0
        eos_token_id = 0
        padding_side = cfg["model"]["padding_side"]
        chat_template = template

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
            if add_generation_prompt:
                text += "<|im_start|>assistant\n"
            return text

        def encode(self, text, add_special_tokens=False):
            if add_special_tokens:
                raise ValueError("toy tokenizer adds no special tokens")
            return [vocab[c] for c in text]

        def convert_ids_to_tokens(self, ids):
            return [inverse.get(i, "<pad>") for i in ids]

    class ToyLM(torch.nn.Module):
        def __init__(self, n):
            super().__init__()
            self.emb = torch.nn.Embedding(n, 32)
            self.pos = torch.nn.Embedding(4096, 32)
            self.proj = torch.nn.Linear(32, n)

        def forward(self, input_ids, attention_mask=None, position_ids=None, use_cache=False, logits_to_keep=0):
            if attention_mask is None:
                attention_mask = torch.ones_like(input_ids)
            if position_ids is None:
                position_ids = (attention_mask.cumsum(-1) - 1).clamp_min(0)
            m = attention_mask.unsqueeze(-1).float()
            x = (self.emb(input_ids) + self.pos(position_ids)) * m          # causal: running mean below
            avg = x.cumsum(1) / attention_mask.float().cumsum(1).clamp_min(1).unsqueeze(-1)
            h = avg + x
            if logits_to_keep:
                h = h[:, -logits_to_keep:, :]
            return SimpleNamespace(logits=self.proj(h))

    with torch.random.fork_rng():
        torch.manual_seed(2026)
        model = ToyLM(len(vocab) + 1).eval()
    model.requires_grad_(False)
    meta = {"model_id": "SYNTHETIC-smoke-toy", "model_revision": "toy-v1", "checkpoint_path": "SYNTHETIC",
            "backend": "toy_cpu", "dtype": "float32", "quantization_config": None, "synthetic_run": True,
            "chat_template_sha256": None, "tokenizer_class": "ToyTokenizer"}
    return ToyTokenizer(), model, meta
