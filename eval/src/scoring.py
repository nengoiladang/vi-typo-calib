"""Log-prob answer scoring for Belebele multiple choice.

Rule (same for A/B/C/D): log P(label | prompt) at the position right after the chat-template generation
prompt, computed in float32 from log_softmax over the full vocabulary. A multi-token label contributes the
SUM of conditional token log-probs. Prediction = argmax over the 4 labels. No sampling, no generation.
"""

from __future__ import annotations

import inspect
import math
from typing import Any, Callable

import torch
import torch.nn.functional as F

from eval.src.prompt import LABELS, encode_prompt, label_token_ids, render_prompt


def _pad(seqs: list[list[int]], pad_id: int, side: str, device) -> tuple[torch.Tensor, torch.Tensor]:
    if side not in ("left", "right"):
        raise ValueError("padding side must be 'left' or 'right'")
    width = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    for i, s in enumerate(seqs):
        if not s:
            raise ValueError("empty prompt")
        t = torch.tensor(s, dtype=torch.long)
        if side == "left":
            ids[i, width - len(s):], mask[i, width - len(s):] = t, 1
        else:
            ids[i, :len(s)], mask[i, :len(s)] = t, 1
    return ids.to(device), mask.to(device)


def _forward(model, ids, mask, side: str, keep: int, use_keep: bool):
    """Return logits for the last `keep` real positions of every row: shape [B, keep, V]."""
    kwargs: dict[str, Any] = {"input_ids": ids, "attention_mask": mask, "use_cache": False}
    # Explicit position_ids: left padding must not shift RoPE positions of the real tokens.
    pos = (mask.long().cumsum(-1) - 1).clamp_min(0)
    kwargs["position_ids"] = pos
    can_keep = use_keep and side == "left" and "logits_to_keep" in inspect.signature(model.forward).parameters
    if can_keep:
        kwargs["logits_to_keep"] = keep
    with torch.inference_mode():
        logits = model(**kwargs).logits
    if can_keep:
        return logits[:, -keep:, :]
    end = (mask.sum(dim=1) - 1) if side == "right" else torch.full((ids.shape[0],), ids.shape[1] - 1, device=ids.device)
    rows = [logits[i, int(e) - keep + 1: int(e) + 1, :] for i, e in enumerate(end.tolist())]
    return torch.stack(rows, dim=0)


def score_prompts(model, prompts: list[list[int]], label_ids: dict[str, list[int]], pad_id: int, side: str,
                  device, use_logits_to_keep: bool = True) -> list[dict[str, float]]:
    """Log-prob of each label for each tokenised prompt (one batch)."""
    single = all(len(v) == 1 for v in label_ids.values())
    scores: list[dict[str, float]] = [{} for _ in prompts]
    if single:
        ids, mask = _pad(prompts, pad_id, side, device)
        last = _forward(model, ids, mask, side, 1, use_logits_to_keep)[:, 0, :].float()
        lp = F.log_softmax(last, dim=-1)
        picked = lp[:, [label_ids[l][0] for l in LABELS]].cpu().tolist()
        for i, row in enumerate(picked):
            scores[i] = dict(zip(LABELS, row))
    else:
        for lab in LABELS:
            toks = label_ids[lab]
            k = len(toks)
            ids, mask = _pad([p + toks[:-1] for p in prompts], pad_id, side, device)
            window = _forward(model, ids, mask, side, k, use_logits_to_keep).float()   # [B, k, V]
            lp = F.log_softmax(window, dim=-1)
            for i in range(len(prompts)):
                scores[i][lab] = float(sum(lp[i, j, t].item() for j, t in enumerate(toks)))
    for s in scores:
        for lab, v in s.items():
            if not math.isfinite(v):
                raise ValueError(f"non-finite log-prob for label {lab}")
    return scores


def pad_id_of(tokenizer) -> int:
    pid = getattr(tokenizer, "pad_token_id", None)
    if pid is None:
        pid = getattr(tokenizer, "eos_token_id", None)
    if pid is None:
        raise ValueError("tokenizer has no pad/eos token")
    return pid


def score_items(items: list[dict], model, tokenizer, cfg: dict, *, device, prompt_hash: str, config_id: str,
                seed: int, condition: str, batch_size: int | None = None, side: str | None = None,
                on_batch: Callable[[list[dict]], None] | None = None,
                use_logits_to_keep: bool = True) -> list[dict]:
    """Score items (already sorted, one condition). Calls on_batch(records) after every batch."""
    model.eval()
    side = side or getattr(tokenizer, "padding_side", None) or cfg["model"]["padding_side"]
    bs = int(batch_size or cfg["scoring"]["batch_size"])
    if bs < 1:
        raise ValueError("batch_size must be >= 1")
    lab_ids = label_token_ids(tokenizer, cfg)
    pad_id = pad_id_of(tokenizer)
    limit = cfg["model"]["max_input_tokens"]
    out: list[dict] = []
    for start in range(0, len(items), bs):
        chunk = items[start:start + bs]
        enc = [encode_prompt(render_prompt(it, tokenizer, cfg), tokenizer, limit) for it in chunk]
        scores = score_prompts(model, [e[0] for e in enc], lab_ids, pad_id, side, device, use_logits_to_keep)
        recs = []
        for it, (ids, trunc), sc in zip(chunk, enc, scores):
            pred = max(LABELS, key=lambda l: sc[l])
            recs.append({
                "item_id": it["item_id"], "passage_id": it["passage_id"], "split": it["split"],
                "config_id": config_id, "seed": int(seed), "condition": condition,
                "logp_A": sc["A"], "logp_B": sc["B"], "logp_C": sc["C"], "logp_D": sc["D"],
                "pred": pred, "answer": it["answer"], "correct": bool(pred == it["answer"]),
                "question_variant_hash": it["question_variant_hash"], "prompt_hash": prompt_hash,
                "n_prompt_tokens": len(ids), "truncated": bool(trunc),
            })
        out.extend(recs)
        if on_batch:
            on_batch(recs)
    return out


def probe_top_tokens(model, tokenizer, items: list[dict], cfg: dict, device, k: int = 5) -> list[dict]:
    """Top-k next tokens after the generation prompt (to confirm label_prefix); dev items only."""
    lab_first = {label_token_ids(tokenizer, cfg)[l][0] for l in LABELS}
    side = cfg["model"]["padding_side"]
    rows = []
    for it in items:
        ids, _ = encode_prompt(render_prompt(it, tokenizer, cfg), tokenizer, cfg["model"]["max_input_tokens"])
        x, m = _pad([ids], pad_id_of(tokenizer), side, device)
        probs = F.softmax(_forward(model, x, m, side, 1, True)[0, 0].float(), dim=-1)
        p, i = probs.topk(k)
        toks = tokenizer.convert_ids_to_tokens(i.tolist())
        rows.append({"item_id": it["item_id"], "top": list(zip(toks, p.tolist())),
                     "top1_is_label": int(i[0]) in lab_first})
    return rows
