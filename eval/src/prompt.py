"""Fixed prompt, prompt hash and label-token inspection for the TV4 Belebele protocol."""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vi_typo_calib.data import digest  # noqa: E402  (same canonical-JSON SHA-256 as TV1)

LABELS = ("A", "B", "C", "D")


def load_config(path: str | Path = ROOT / "eval" / "config" / "eval.yaml") -> dict[str, Any]:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if tuple(cfg["scoring"]["labels"]) != LABELS:
        raise ValueError("scoring.labels must be exactly A, B, C, D")
    return cfg


def compute_prompt_hash(cfg: dict[str, Any]) -> str:
    """Hash of everything that defines what the model sees and how a label is scored."""
    p, s, m = cfg["prompt"], cfg["scoring"], cfg["model"]
    return digest({
        "prompt_version": p["prompt_version"], "system_prompt": p["system_prompt"],
        "user_template": p["user_template"], "use_chat_template": bool(p["use_chat_template"]),
        "add_generation_prompt": bool(p["add_generation_prompt"]), "labels": list(s["labels"]),
        "label_prefix": s["label_prefix"], "multi_token_rule": s["multi_token_rule"],
        "model_id": m["model_id"], "revision": m["revision"],
    })


def build_messages(item: dict, cfg: dict[str, Any]) -> list[dict[str, str]]:
    p = cfg["prompt"]
    user = p["user_template"].format(
        passage=item["passage"], question=item["question"], choice_A=item["choice_A"],
        choice_B=item["choice_B"], choice_C=item["choice_C"], choice_D=item["choice_D"]).rstrip("\n")
    return [{"role": "system", "content": p["system_prompt"].strip()}, {"role": "user", "content": user}]


def render_prompt(item: dict, tokenizer: Any, cfg: dict[str, Any]) -> str:
    """Qwen chat template + generation prompt; the next token is the answer letter."""
    if not cfg["prompt"]["use_chat_template"]:
        raise ValueError("This protocol requires the chat template")
    return tokenizer.apply_chat_template(
        build_messages(item, cfg), tokenize=False,
        add_generation_prompt=bool(cfg["prompt"]["add_generation_prompt"]))


def encode_prompt(text: str, tokenizer: Any, max_tokens: int) -> tuple[list[int], bool]:
    """Encode without extra special tokens; never silently remove passage or prompt text."""
    ids = list(tokenizer.encode(text, add_special_tokens=False))
    if len(ids) > max_tokens:
        raise ValueError(f"Prompt has {len(ids)} tokens > max_input_tokens={max_tokens}; review the protocol before running")
    return ids, False


def label_token_ids(tokenizer: Any, cfg: dict[str, Any]) -> dict[str, list[int]]:
    prefix = cfg["scoring"]["label_prefix"]
    out = {}
    for lab in LABELS:
        ids = list(tokenizer.encode(prefix + lab, add_special_tokens=False))
        if not ids:
            raise ValueError(f"label {lab!r} encodes to no tokens")
        out[lab] = ids
    return out


def inspect_labels(tokenizer: Any) -> list[dict[str, Any]]:
    rows = []
    for variant, prefix in (("không khoảng trắng đầu", ""), ("có khoảng trắng đầu", " ")):
        for lab in LABELS:
            ids = list(tokenizer.encode(prefix + lab, add_special_tokens=False))
            rows.append({"variant": variant, "text": prefix + lab, "label": lab, "n_tokens": len(ids),
                         "kind": "đơn" if len(ids) == 1 else "đa", "token_ids": ids,
                         "pieces": tokenizer.convert_ids_to_tokens(ids)})
    return rows


def chat_template_sha256(tokenizer: Any) -> str | None:
    tpl = getattr(tokenizer, "chat_template", None)
    return hashlib.sha256(tpl.encode("utf-8")).hexdigest() if isinstance(tpl, str) else None


def render_label_report(rows: list[dict], *, probe: list[dict] | None, meta: dict, cfg: dict) -> str:
    md = ["# Kiểm tra token nhãn A/B/C/D\n\n",
          "Bảng sinh từ code (`python eval/src/prompt.py --inspect-labels`), không nhập tay.\n\n",
          f"- Model: `{meta['model_id']}`, revision `{meta['revision']}`\n",
          f"- Tokenizer: `{meta['tokenizer_class']}`, SHA-256 chat template: `{meta['chat_template_sha256']}`\n",
          f"- `prompt_hash`: `{compute_prompt_hash(cfg)}`\n",
          f"- `label_prefix` đang dùng trong `eval.yaml`: `{cfg['scoring']['label_prefix']!r}`\n",
          f"- Quy tắc nhãn đa token: `{cfg['scoring']['multi_token_rule']}` (áp dụng cho cả 4 nhãn)\n\n",
          "## Mã hóa nhãn\n\n| Biến thể | Chuỗi | Nhãn | Số token | Đơn/đa | Token ID | Token |\n| --- | --- | --- | ---: | --- | --- | --- |\n"]
    for r in rows:
        md.append(f"| {r['variant']} | `{r['text']!r}` | {r['label']} | {r['n_tokens']} | {r['kind']} | `{r['token_ids']}` | `{r['pieces']}` |\n")
    if probe:
        md.append("\n## Token mà mô hình thực sự dự đoán ngay sau generation prompt (câu DEV, top-5)\n\n"
                  "| item_id | top-5 (token: xác suất) | token top-1 là nhãn? |\n| --- | --- | --- |\n")
        for p in probe:
            top = ", ".join(f"`{t!r}`: {pr:.4f}" for t, pr in p["top"])
            md.append(f"| {p['item_id']} | {top} | {'có' if p['top1_is_label'] else 'KHÔNG'} |\n")
        md.append(f"\nSố câu dò: {len(probe)}; top-1 là một trong 4 nhãn: {sum(p['top1_is_label'] for p in probe)}/{len(probe)}.\n")
    return "".join(md)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "eval" / "config" / "eval.yaml"))
    ap.add_argument("--inspect-labels", action="store_true")
    ap.add_argument("--probe-model", action="store_true", help="also load the FP16 model (GPU) and show top-5 next tokens on dev")
    ap.add_argument("--probe-items", type=int, default=8)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=str(ROOT / "eval" / "qa" / "label_token_check.md"))
    args = ap.parse_args()
    cfg = load_config(args.config)
    print(f"prompt_hash={compute_prompt_hash(cfg)}")
    if not args.inspect_labels:
        return
    from transformers import AutoTokenizer  # needs transformers (Kaggle)
    m = cfg["model"]
    tok = AutoTokenizer.from_pretrained(m["model_id"], revision=m["revision"], trust_remote_code=False)
    rows = inspect_labels(tok)
    meta = {"model_id": m["model_id"], "revision": m["revision"], "tokenizer_class": type(tok).__name__,
            "chat_template_sha256": chat_template_sha256(tok)}
    probe = None
    if args.probe_model:
        from eval.src.run_eval import load_model
        from eval.src.scoring import probe_top_tokens
        from eval.src.data_belebele import check_dataset, load_split
        import torch
        data = ROOT / cfg["data"]["parquet"]
        check_dataset(data, ROOT / cfg["data"]["tv2_dir"])
        device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        tok, model, _ = load_model(cfg, "fp16", None, device)
        items = load_split(data, "dev", "clean", limit=args.probe_items)
        probe = probe_top_tokens(model, tok, items, cfg, device)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(render_label_report(rows, probe=probe, meta=meta, cfg=cfg), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
