"""Optional TV1/TV3 activation analysis. No labels, test prompts or changes to AWQ."""
import argparse
import time
from pathlib import Path

from eval.src.data_belebele import load_split
from eval.src.prompt import load_config, render_prompt
from quant.manifest_adapter import load_and_validate_manifest, load_quant_config
from quant.week2 import ROOT, PARQUET, ORDER, preflight, read_json, export_reports
from vi_typo_calib.data import NOISE_TYPES, write_json


def question_tokens(item, tok, cfg):
    # Locate the question field exactly even if its text also occurs in the passage.
    marker = "__CT08_QUESTION_FIELD__"
    prompt = render_prompt(item, tok, cfg)
    prefix, suffix = render_prompt(dict(item, question=marker), tok, cfg).split(marker)
    if prompt != prefix + item["question"] + suffix:
        raise ValueError("Prompt template changed the question")
    left, right = len(prefix), len(prefix) + len(item["question"])
    encoded = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = encoded["input_ids"], encoded["offset_mapping"]
    special = set(tok.all_special_ids)
    mask = [a < right and b > left and b > a and t not in special
            for t, (a, b) in zip(ids, offsets, strict=True)]
    if not any(mask) or len(ids) > cfg["model"]["max_input_tokens"]:
        raise ValueError(f"Empty or overlong question span: {item['item_id']}")
    return ids, mask


def cosine(a, b):
    import torch
    a, b = a.double(), b.double()
    den = torch.linalg.vector_norm(a) * torch.linalg.vector_norm(b)
    return float(torch.dot(a, b) / den) if den else None


def capture(model, layers, samples, device, width=1536):
    """One sequence per forward, no padding. Keep channel sums only."""
    import torch
    sums = {i: torch.zeros(width, dtype=torch.float32, device=device) for i in layers}
    handles, seen = [], set()

    def hook(i):
        def record(module, args):
            h = args[0]
            if i in seen or h.shape != (1, len(mask), width):
                raise ValueError(f"Unexpected q_proj input at layer {i}: {h.shape}")
            seen.add(i)
            sums[i].add_(h[0, selected].float().abs().sum(dim=0))
        return record

    t0 = time.monotonic()
    n = total = 0
    try:
        for i in layers:
            handles.append(model.get_submodule(f"model.layers.{i}.self_attn.q_proj").register_forward_pre_hook(hook(i)))
        with torch.inference_mode():
            for ids, mask in samples:
                if len(ids) != len(mask) or not any(mask):
                    raise ValueError("Invalid activation mask")
                selected = torch.tensor(mask, dtype=torch.bool, device=device)
                seen.clear()
                model.model(input_ids=torch.tensor([ids], device=device), use_cache=False)
                if seen != set(layers):
                    raise ValueError("Missing layer activations")
                n += sum(mask)
                total += len(ids)
    finally:
        for handle in handles:
            handle.remove()
    if not n or not all(torch.isfinite(value).all() for value in sums.values()):
        raise ValueError("No finite activation means")
    means = {i: vec.cpu() / n for i, vec in sums.items()}
    info = dict(sequences=len(samples), forwarded_tokens=total, selected_tokens=n,
                seconds=round(time.monotonic()-t0, 4))
    return means, info


def run(inputs, out, mode):
    import torch
    from eval.src.run_eval import load_model
    jobs, report = preflight(inputs)
    progress = read_json(out / "progress_manifest.json")
    if (progress["status"] != "complete" or [r["code"] for r in progress["runs"]] != ORDER
            or read_json(out / "environment.json")["data"] != report["data_sha256"]):
        raise ValueError("Finish all nine production checkpoints and dev QA first")
    cfg = load_config()
    spec = read_json(ROOT / "configs/tv1_week2.json")["ct08"]
    layers = spec["input_layers_zero_based"]
    seeds = spec["seeds_in_priority_order"] if mode == "all" else [17]
    t0 = time.monotonic()
    tok, model, meta = load_model(cfg, "fp16", None, "cuda:0")
    if not tok.is_fast or meta["dtype"] != "float16":
        raise ValueError("Fast Qwen tokenizer and FP16 required")
    sets = {}
    for j in jobs:
        if j["seed"] in seeds and j["method"] != "clean_random":
            _, rows = load_and_validate_manifest(j["manifest"], load_quant_config())
            sets[j["code"]] = [(r["input_ids"], [True]*len(r["input_ids"])) for r in rows]
    for k in NOISE_TYPES:
        sets[k] = [question_tokens(r, tok, cfg) for r in load_split(PARQUET, "dev", k)]
    if mode == "pilot":
        sets = {k: v[:spec["pilot_sequences"]//4] for k, v in sets.items()}
    result = dict(mode=mode, model=meta["model_id"], revision=meta["model_revision"], layers=layers,
                  data_sha256=report["data_sha256"], prompt_hash=report["prompt_hash"],
                  gpu=torch.cuda.get_device_name(0), groups={}, comparisons=[])
    vectors = {}
    torch.cuda.reset_peak_memory_stats()
    for name, samples in sets.items():
        vectors[name], info = capture(model, layers, samples, "cuda:0")
        if name in NOISE_TYPES:
            info["data_sha256"] = report["data_sha256"]
        else:
            info["manifest_sha256"] = report["manifests"][name]["manifest_sha256"]
            if mode != "pilot" and info["selected_tokens"] != 65536:
                raise ValueError(f"Invalid calibration mask for {name}")
        result["groups"][name] = info
        print(name, info, flush=True)
    if mode == "pilot":
        counts = {j["code"]: j["audit"]["selected_sequences"] for j in jobs}
        for label, subset in (("17", [17]), ("all", spec["seeds_in_priority_order"])):
            sec = sum(result["groups"][k]["seconds"] * report["dev"][k] / len(sets[k]) for k in NOISE_TYPES)
            sec += sum(result["groups"][m+"17"]["seconds"] * counts[m+str(s)] / len(sets[m+"17"])
                       for s in subset for m in "RS")
            result.setdefault("estimated_minutes_with_reserve", {})[label] = round(
                (spec["estimated_setup_seconds"] + sec) * (1 + spec["reserve_fraction"]) / 60, 2)
    else:
        for seed in seeds:
            for k in NOISE_TYPES:
                for i in layers:
                    r, s = (cosine(vectors[m+str(seed)][i], vectors[k][i]) for m in "RS")
                    result["comparisons"].append(dict(seed=seed, noise=k, layer=i, cosine_R=r, cosine_S=s,
                        delta=None if r is None or s is None else s-r))
    result.update(total_seconds=round(time.monotonic()-t0, 2),
                  peak_mib=round(torch.cuda.max_memory_allocated()/2**20, 1),
                  means={k: {i: v.tolist() for i, v in x.items()} for k, x in vectors.items()})
    write_json(out / f"ct08_{mode}.json", result)
    export_reports(out)
    print(result.get("estimated_minutes_with_reserve", result["comparisons"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT / "week2_inputs")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=["pilot", "17", "all"], required=True)
    args = parser.parse_args()
    run(args.inputs, args.output, args.mode)
