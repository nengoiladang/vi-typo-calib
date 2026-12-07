"""VRAM and latency benchmark for FP16 and 4-bit AWQ checkpoints (>=20 prompts, warm-up + 3 runs)."""

from __future__ import annotations

import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from vi_typo_calib.data import write_json

from .awq_runner import runtime_metadata
from .manifest_adapter import load_quant_config
from .trial_manifest import BUILTIN_TRIAL_PASSAGES

DEFAULT_BENCH_PROMPTS = [
    f"Đoạn văn: {passage}\nCâu hỏi: Ý chính của đoạn văn trên là gì?\nTrả lời ngắn gọn:"
    for passage in BUILTIN_TRIAL_PASSAGES
] + [
    "Đoạn văn: Hội An là đô thị cổ nằm ở hạ lưu sông Thu Bồn, tỉnh Quảng Nam, nổi tiếng với kiến trúc gỗ truyền thống.\nCâu hỏi: Hội An thuộc tỉnh nào?\nTrả lời ngắn gọn:",
    "Đoạn văn: Đờn ca tài tử Nam Bộ là loại hình nghệ thuật dân gian đặc trưng của miền Tây Nam Bộ, được UNESCO ghi danh.\nCâu hỏi: Loại hình nghệ thuật này phổ biến ở vùng nào?\nTrả lời ngắn gọn:",
    "Đoạn văn: Đỉnh Fansipan thuộc dãy Hoàng Liên Sơn có độ cao 3.143 mét, được mệnh danh là nóc nhà Đông Dương.\nCâu hỏi: Đỉnh Fansipan thuộc dãy núi nào?\nTrả lời ngắn gọn:",
    "Đoạn văn: Cầu Long Biên bắc qua sông Hồng tại Hà Nội được xây dựng từ đầu thế kỷ hai mươi với kết cấu thép đặc trưng.\nCâu hỏi: Cầu Long Biên bắc qua con sông nào?\nTrả lời ngắn gọn:",
]


def _sync(device: str, torch) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def benchmark_checkpoint(
    checkpoint_path: str | None,
    output_json: str | Path,
    *,
    config_path: str | Path | None = None,
    device: str = "cuda:0",
    prompts: list[str] | None = None,
    warmup_prompts: int | None = None,
    num_runs: int | None = None,
    max_new_tokens: int | None = None,
    cache_dir: str | None = None,
    local_files_only: bool = False,
) -> dict[str, Any]:
    """Measure loaded VRAM, peak VRAM, TTFT, decode tok/s, and actual generated token count."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg = load_quant_config(config_path)
    bcfg = cfg["benchmark"]
    prompts_list = prompts or DEFAULT_BENCH_PROMPTS[: int(bcfg["num_prompts"])]
    if len(prompts_list) < 20:
        raise ValueError(f"Protocol requires at least 20 fixed prompts, got {len(prompts_list)}")

    n_warmup = int(warmup_prompts if warmup_prompts is not None else bcfg["warmup_prompts"])
    n_runs = int(num_runs if num_runs is not None else bcfg["num_runs"])
    gen_tokens = int(max_new_tokens if max_new_tokens is not None else bcfg["max_new_tokens"])

    use_cuda = device.startswith("cuda") and torch.cuda.is_available()
    if device.startswith("cuda") and not use_cuda:
        raise RuntimeError(f"Requested {device} without CUDA")

    is_fp16 = checkpoint_path is None
    target = cfg["model_id"] if is_fp16 else str(checkpoint_path)
    hf_kwargs: dict[str, Any] = {
        "trust_remote_code": False,
        "cache_dir": cache_dir,
        "local_files_only": local_files_only,
    }

    if is_fp16:
        tokenizer = AutoTokenizer.from_pretrained(target, revision=cfg["model_revision"], **hf_kwargs)
        model = AutoModelForCausalLM.from_pretrained(
            target,
            revision=cfg["model_revision"],
            torch_dtype=getattr(torch, cfg["dtype"]),
            attn_implementation=cfg["attn_implementation"],
            use_safetensors=True,
            device_map=device if use_cuda else None,
            **hf_kwargs,
        )
    else:
        try:
            tokenizer = AutoTokenizer.from_pretrained(target, trust_remote_code=False)
        except Exception:
            tokenizer = AutoTokenizer.from_pretrained(cfg["model_id"], revision=cfg["model_revision"], **hf_kwargs)
        model = AutoModelForCausalLM.from_pretrained(
            target,
            torch_dtype="auto",
            trust_remote_code=False,
            device_map=device if use_cuda else None,
        )
    if not use_cuda:
        model = model.to(device)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.eval()
    model.requires_grad_(False)

    if use_cuda:
        _sync(device, torch)
        loaded_vram_mb = round(torch.cuda.memory_allocated(device) / 2**20, 1)
        torch.cuda.reset_peak_memory_stats(device)
    else:
        loaded_vram_mb = None

    def measure_one(prompt_text: str) -> tuple[float, float, int]:
        inputs = tokenizer(prompt_text, return_tensors="pt").to(device if use_cuda else "cpu")
        with torch.inference_mode():
            _sync(device, torch)
            t0 = time.perf_counter()
            out_first = model.generate(
                **inputs,
                max_new_tokens=1,
                min_new_tokens=1,
                do_sample=False,
                use_cache=True,
            )
            _sync(device, torch)
            ttft_ms = (time.perf_counter() - t0) * 1000.0

            _sync(device, torch)
            t1 = time.perf_counter()
            out_full = model.generate(
                **inputs,
                max_new_tokens=gen_tokens,
                do_sample=False,
                use_cache=True,
            )
            _sync(device, torch)
            total_s = time.perf_counter() - t1

        n_generated = int(out_full.shape[1] - inputs["input_ids"].shape[1])
        del out_first, out_full
        return ttft_ms, total_s, n_generated

    for idx in range(n_warmup):
        measure_one(prompts_list[idx % len(prompts_list)])

    if use_cuda:
        _sync(device, torch)
        torch.cuda.reset_peak_memory_stats(device)

    runs_summary: list[dict[str, Any]] = []
    for run_idx in range(1, n_runs + 1):
        ttfts: list[float] = []
        decode_times: list[float] = []
        gen_counts: list[int] = []
        for prompt_text in prompts_list:
            ttft_ms, total_s, n_gen = measure_one(prompt_text)
            ttfts.append(ttft_ms)
            # Approximate decode duration excluding first-token prefill when n_gen > 1
            decode_s = max(1e-6, total_s - (ttft_ms / 1000.0))
            decode_times.append(decode_s)
            gen_counts.append(n_gen)
        total_gen = sum(gen_counts)
        total_decode_s = sum(decode_times)
        total_wall_s = sum(decode_times) + sum(ttfts) / 1000.0
        runs_summary.append({
            "run": run_idx,
            "mean_ttft_ms": round(statistics.mean(ttfts), 2),
            "median_ttft_ms": round(statistics.median(ttfts), 2),
            "total_generated_tokens": total_gen,
            "mean_generated_tokens_per_prompt": round(statistics.mean(gen_counts), 2),
            "min_generated_tokens": min(gen_counts),
            "max_generated_tokens": max(gen_counts),
            "decode_tok_per_sec": round(max(0, total_gen - len(prompts_list)) / total_decode_s, 2),
            "overall_tok_per_sec": round(total_gen / total_wall_s, 2),
        })

    peak_alloc = round(torch.cuda.max_memory_allocated(device) / 2**20, 1) if use_cuda else None
    peak_resv = round(torch.cuda.max_memory_reserved(device) / 2**20, 1) if use_cuda else None
    qc = getattr(model.config, "quantization_config", None)

    report = {
        "benchmark_version": "tv3-bench-v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": target,
        "is_fp16_reference": is_fp16,
        "device": device,
        "gpu": torch.cuda.get_device_name(device) if use_cuda else "CPU",
        "num_prompts": len(prompts_list),
        "warmup_prompts": n_warmup,
        "num_runs": n_runs,
        "max_new_tokens": gen_tokens,
        "loaded_vram_mb": loaded_vram_mb,
        "peak_vram_allocated_mb": peak_alloc,
        "peak_vram_reserved_mb": peak_resv,
        "quantization_config": qc.to_dict() if hasattr(qc, "to_dict") else qc,
        "runtime": runtime_metadata(),
        "runs": runs_summary,
    }
    write_json(output_json, report)
    return report
