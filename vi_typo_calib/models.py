"""Explicit pretrained FP16 adapter; smoke backend is never selected implicitly."""

from __future__ import annotations

import re


def load_huggingface(model_id: str, revision: str, device: str, *, cache_dir=None,
                     local_files_only=False, attn_implementation="sdpa"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
        raise ValueError("Use a pinned 40-character model commit SHA for --revision (not main)")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Enable a Kaggle GPU or explicitly use --device cpu")
    torch.manual_seed(2026)
    torch.use_deterministic_algorithms(True)
    common = {"revision": revision, "cache_dir": cache_dir, "local_files_only": local_files_only,
              "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(model_id, **common)
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer has neither padding nor EOS token")
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.float16, attn_implementation=attn_implementation, use_safetensors=True, **common
    ).to(device)
    model.eval()
    model.requires_grad_(False)
    if any(p.is_floating_point() and p.dtype != torch.float16 for p in model.parameters()):
        raise ValueError("Model parameters must all be FP16 for this protocol")
    resolved = getattr(model.config, "_commit_hash", None)
    if resolved and resolved.lower() != revision.lower():
        raise ValueError("Loaded model revision differs from requested revision")
    metadata = {"model_id": model_id, "revision": revision.lower(), "tokenizer_revision": revision.lower(),
                "dtype": "float16", "loss_dtype": "float32", "attention_backend": attn_implementation,
                "synthetic": False, "chat_template": None, "add_special_tokens": False,
                "device_name": torch.cuda.get_device_name(device) if device.startswith("cuda") else "CPU"}
    return tokenizer, model, metadata
