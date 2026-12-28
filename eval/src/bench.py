"""VRAM / latency benchmark template (TV3 reuses it in week 3).

>=20 fixed dev prompts (item_ids are saved), warm-up, 3 timed runs, cuda.synchronize around every timer.
Reported separately per mode: peak VRAM (allocated/reserved), TTFT, decode tokens/s, generated tokens.
  natural : real task, model emits letter+EOS -> few tokens (decode speed NOT meaningful)
  forced  : min_new_tokens = max_new_tokens -> stable decode speed
"""

from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.src.data_belebele import check_dataset, load_split  # noqa: E402
from eval.src.prompt import compute_prompt_hash, encode_prompt, load_config, render_prompt  # noqa: E402
from vi_typo_calib.data import write_json  # noqa: E402

GenFn = Callable[[list[int], int, int], tuple[float, float, int]]   # (ids, min_new, max_new) -> (ttft_s, total_s, n_new)


def sync(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def hf_generate_fn(model, tokenizer, device: str) -> GenFn:
    from transformers import LogitsProcessor, LogitsProcessorList

    class FirstToken(LogitsProcessor):
        def __init__(self):
            self.t = None

        def __call__(self, input_ids, scores):       # first call = right after prefill
            if self.t is None:
                sync(device)
                self.t = time.perf_counter()
            return scores

    def gen(ids, min_new, max_new):
        x = torch.tensor([ids], dtype=torch.long, device=device)
        probe = FirstToken()
        sync(device)
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=max_new,
                                 min_new_tokens=min_new, do_sample=False, use_cache=True,
                                 logits_processor=LogitsProcessorList([probe]), pad_token_id=tokenizer.pad_token_id)
        sync(device)
        t1 = time.perf_counter()
        return (probe.t or t1) - t0, t1 - t0, int(out.shape[1] - x.shape[1])
    return gen


def toy_generate_fn(model) -> GenFn:
    def gen(ids, min_new, max_new):
        cur = torch.tensor([ids])
        t0, first = time.perf_counter(), None
        with torch.inference_mode():
            for _ in range(max_new):
                nxt = model(input_ids=cur, attention_mask=torch.ones_like(cur)).logits[:, -1].argmax(-1, keepdim=True)
                first = first or time.perf_counter()
                cur = torch.cat([cur, nxt], 1)
        t1 = time.perf_counter()
        return first - t0, t1 - t0, max_new
    return gen


def measure(gen: GenFn, prompts: list[list[int]], *, warmup: int, runs: int, min_new: int, max_new: int, device: str) -> dict:
    for ids in prompts[:warmup]:                       # warm-up: excluded from timing and peak VRAM
        gen(ids, min_new, max_new)
    use_cuda = device.startswith("cuda") and torch.cuda.is_available()
    if use_cuda:
        sync(device)
        torch.cuda.reset_peak_memory_stats(device)
    recs = []
    for r in range(1, runs + 1):
        ttft, tot, n = [], [], []
        for ids in prompts:
            a, b, k = gen(ids, min_new, max_new)
            ttft.append(a), tot.append(b), n.append(k)
        decode = [(k - 1) / (b - a) for a, b, k in zip(ttft, tot, n) if k > 1 and b > a]
        recs.append({"run": r, "ttft_ms_mean": statistics.mean(ttft) * 1e3,
                     "ttft_ms_median": statistics.median(ttft) * 1e3,
                     "generated_tokens_total": sum(n), "generated_tokens_mean": statistics.mean(n),
                     "generated_tokens_min": min(n), "generated_tokens_max": max(n),
                     "decode_tok_per_s": statistics.mean(decode) if decode else None,
                     "throughput_tok_per_s": sum(n) / sum(tot), "wall_s": sum(tot)})
    peak = ({"peak_allocated_mb": torch.cuda.max_memory_allocated(device) / 2**20,
             "peak_reserved_mb": torch.cuda.max_memory_reserved(device) / 2**20} if use_cuda
            else {"peak_allocated_mb": None, "peak_reserved_mb": None})
    return {"min_new_tokens": min_new, "max_new_tokens": max_new, "runs": recs, **peak}


def render_md(rep: dict) -> str:
    md = ["# Mẫu đo VRAM / độ trễ\n\n"]
    if rep["synthetic_run"]:
        md.append("> **Smoke test (mô hình đồ chơi CPU), không phải kết quả đo.**\n\n")
    md += [f"- Cấu hình: `{rep['config_id']}`, model `{rep['model_id']}` (`{rep['model_revision']}`)\n",
           f"- Checkpoint: `{rep['checkpoint_path']}`; backend `{rep['backend']}`; dtype `{rep['dtype']}`\n",
           f"- GPU/thiết bị: `{rep['gpu']}` (`{rep['device']}`); torch `{rep['libraries'].get('torch')}`, transformers `{rep['libraries'].get('transformers')}`\n",
           f"- {rep['num_prompts']} prompt dev cố định (`item_ids` trong JSON), warm-up {rep['warmup']}, {rep['num_runs']} lượt đo; `prompt_hash` `{rep['prompt_hash']}`\n",
           f"- VRAM sau khi nạp mô hình (MB): {rep['vram_after_load_mb']}\n\n"]
    for mode in ("natural", "forced"):
        m = rep["modes"][mode]
        md.append(f"## Chế độ `{mode}` (min_new={m['min_new_tokens']}, max_new={m['max_new_tokens']})\n\n"
                  f"- Peak VRAM allocated / reserved (MB): {m['peak_allocated_mb']} / {m['peak_reserved_mb']}\n\n"
                  "| Lượt | TTFT TB (ms) | TTFT median (ms) | Token sinh/prompt (TB, min-max) | Tổng token | Decode (tok/s) | Throughput (tok/s) |\n"
                  "| ---: | ---: | ---: | --- | ---: | ---: | ---: |\n")
        for r in m["runs"]:
            dec = f"{r['decode_tok_per_s']:.2f}" if r["decode_tok_per_s"] else "-"
            md.append(f"| {r['run']} | {r['ttft_ms_mean']:.2f} | {r['ttft_ms_median']:.2f} | {r['generated_tokens_mean']:.2f} "
                      f"({r['generated_tokens_min']}-{r['generated_tokens_max']}) | {r['generated_tokens_total']} | {dec} | {r['throughput_tok_per_s']:.2f} |\n")
        md.append("\n")
    md.append("Chế độ `natural` phản ánh tác vụ thật (ít token sinh nên tốc độ decode không đáng tin); dùng `forced` để so sánh tốc độ decode.\n")
    return "".join(md)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config_id", default="fp16")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--config", default=str(ROOT / "eval" / "config" / "eval.yaml"))
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--min_new_tokens", type=int, default=None, help="override forced-mode min_new_tokens")
    ap.add_argument("--max_new_tokens", type=int, default=None, help="override forced-mode max_new_tokens")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    b = cfg["benchmark"]
    forced_min = b["forced_new_tokens"] if args.min_new_tokens is None else args.min_new_tokens
    forced_max = b["forced_new_tokens"] if args.max_new_tokens is None else args.max_new_tokens
    parquet = args.dataset or ROOT / cfg["data"]["parquet"]
    check_dataset(parquet, ROOT / cfg["data"]["tv2_dir"])
    items = load_split(parquet, "dev", "clean", b["num_prompts"])
    if len(items) < 20:
        raise ValueError("benchmark needs >= 20 prompts")
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    if args.smoke:
        from eval.src.smoke_backend import make_smoke_backend
        tok, model, meta = make_smoke_backend(items, cfg)
        device, gen = "cpu", toy_generate_fn(model)
    else:
        from eval.src.run_eval import load_model
        tok, model, meta = load_model(cfg, args.config_id, args.checkpoint, device)
        gen = hf_generate_fn(model, tok, device)
    use_cuda = device.startswith("cuda") and torch.cuda.is_available()
    after_load = round(torch.cuda.memory_allocated(device) / 2**20, 1) if use_cuda else None
    prompts = [encode_prompt(render_prompt(it, tok, cfg), tok, cfg["model"]["max_input_tokens"])[0] for it in items]
    modes = {
        "natural": measure(gen, prompts, warmup=b["warmup_prompts"], runs=b["num_runs"], min_new=0,
                           max_new=b["natural_max_new_tokens"], device=device),
        "forced": measure(gen, prompts, warmup=b["warmup_prompts"], runs=b["num_runs"], min_new=forced_min,
                          max_new=forced_max, device=device)}
    from eval.src.run_eval import library_versions
    rep = {"config_id": args.config_id, "model_id": meta["model_id"], "model_revision": meta["model_revision"],
           "quant_run_id": meta.get("quant_run_id"), "calibration_seed": meta.get("calibration_seed"),
           "checkpoint_files_sha256": meta.get("checkpoint_files_sha256"), "trial_run": meta.get("trial_run"),
           "chat_template_sha256": meta.get("chat_template_sha256"),
           "tokenizer_vocab_sha256": meta.get("tokenizer_vocab_sha256"),
           "checkpoint_path": meta["checkpoint_path"], "backend": meta["backend"], "dtype": meta["dtype"],
           "quantization_config": meta["quantization_config"], "device": device,
           "gpu": torch.cuda.get_device_name(device) if use_cuda else "CPU", "synthetic_run": meta["synthetic_run"],
           "prompt_hash": compute_prompt_hash(cfg), "num_prompts": len(items), "item_ids": [i["item_id"] for i in items],
           "warmup": b["warmup_prompts"], "num_runs": b["num_runs"], "vram_after_load_mb": after_load,
           "libraries": library_versions(), "modes": modes, "timestamp_utc": datetime.now(timezone.utc).isoformat()}
    out = Path(args.out_dir or ROOT / cfg["paths"]["bench"])
    out.mkdir(parents=True, exist_ok=True)
    stem = f"bench__{args.config_id}" + ("__smoke" if args.smoke else "")
    write_json(out / f"{stem}.json", rep)
    (out / f"{stem}.md").write_text(render_md(rep), encoding="utf-8")
    print(f"wrote {out / (stem + '.json')}")


if __name__ == "__main__":
    main()
