"""Small, untrained FP16 causal model for plumbing tests, NOT scientific results."""

from types import SimpleNamespace

from .data import digest


class CharacterTokenizer:
    pad_token_id = 0
    all_special_ids = [0]

    def __init__(self, rows):
        characters = set()
        for row in rows:
            for text in [row["clean_prefix"], row["continuation"], *row["noisy_prefixes"].values()]:
                characters.update(text)
        self.vocabulary = {char: i + 1 for i, char in enumerate(sorted(characters))}

    def encode(self, text, add_special_tokens=False):
        if add_special_tokens:
            raise ValueError("Smoke tokenizer has no special-token insertion")
        return [self.vocabulary[char] for char in text]


def make_smoke_backend(rows):
    import torch

    tokenizer = CharacterTokenizer(rows)

    class ToyCausalLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = torch.nn.Embedding(len(tokenizer.vocabulary) + 1, 24)
            self.projection = torch.nn.Linear(24, len(tokenizer.vocabulary) + 1)

        def forward(self, input_ids, attention_mask, use_cache=False):
            # Cumulative context makes the model causal and sensitive to prefix changes.
            embeddings = self.embedding(input_ids) * attention_mask.unsqueeze(-1)
            positions = torch.arange(1, input_ids.shape[1] + 1, device=input_ids.device)
            weights = attention_mask * positions
            denominator = weights.cumsum(1).clamp_min(1).unsqueeze(-1)
            history = ((embeddings.float() * positions[None, :, None]).cumsum(1) / denominator).to(embeddings.dtype)
            # Include the last character so adjacent swaps can affect predictions as well.
            return SimpleNamespace(logits=self.projection(history + embeddings))

    with torch.random.fork_rng():
        torch.manual_seed(2026)
        model = ToyCausalLM().half().eval()
    model.requires_grad_(False)
    metadata = {"model_id": "SYNTHETIC-untrained-causal-smoke", "revision": "toy-v1-seed-2026",
                "tokenizer_revision": digest(tokenizer.vocabulary), "dtype": "float16",
                "loss_dtype": "float32", "synthetic": True, "device_name": "CPU",
                "warning": "Character tokens and random weights: not Qwen scores or a calibration corpus"}
    return tokenizer, model, metadata
