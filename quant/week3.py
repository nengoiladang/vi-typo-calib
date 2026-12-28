"""TV3 Week 3. Benchmark the four fixed models on clean dev only, on one CUDA device."""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from eval.src.prompt import compute_prompt_hash, encode_prompt, load_config, render_prompt
from vi_typo_calib.data import VARIANTS, digest, file_digest, write_json

ROOT = Path(__file__).resolve().parents[1]
METHODS = {"C": "clean_random", "R": "mixed_random", "S": "mixed_sensitive"}
MODELS = {"F": ("fp16", 0), **{k+"17": (v, 17) for k, v in METHODS.items()}}
DEVICE = "cuda:0"
PLAN_NAME = "tv3_week3_input.json"
DEMO = "bele-06c09c461e5cb423-1"
# Canonical JSON of the first 20 frozen clean IDs, then their Qwen token lists in the same order.
ID_DIGEST = "1ec84d97d6afbac138ab3882fe3fc07e95a617be14b1dee36388ae15354903f0"
TOKEN_DIGEST = "0d228aea8545daf1e71392b1d27e3bd4f694d5d4ca4a7dc38d052b5bee9b937a"
BENCH = dict(num_prompts=20, warmup_prompts=3, num_runs=3, natural_max_new_tokens=16, forced_new_tokens=64)
MODES = {"natural": (0, 16), "forced": (64, 64)}


def read(path):
    return json.loads(Path(path).read_bytes())


def source_digest():
    files = ["quant/week3.py", "quant/checkpoint.py", "eval/src/run_eval.py",
             "eval/src/bench.py", "eval/src/prompt.py", "eval/src/scoring.py", "eval/src/data_belebele.py"]
    return digest({p: (ROOT / p).read_text(encoding="utf-8") for p in files})


def check_plan(plan, cfg, policy):
    ev = cfg["evaluation"]
    if (policy.get("test_authorized") is not False or ev.get("allow_test_eval") is not False
            or ev["active_split"] != "dev" or plan["scope"] != "dev" or plan["test_evaluation"] != "locked"):
        raise PermissionError("Week 3 benchmark requires a locked test split and dev only")
    items = plan["prompts"]
    ids = [row["item_id"] for row in items]
    if (plan["source_sha256"] != source_digest() or cfg["benchmark"] != BENCH or plan["benchmark"] != BENCH
            or plan["model"] != cfg["model"] or plan["scoring"] != cfg["scoring"]
            or cfg["model"]["attn_implementation"] != "sdpa" or cfg["model"]["dtype"] != "float16"
            or cfg["model"]["revision"] != policy["revision"] or cfg["model"]["model_id"] != policy["model_id"]
            or cfg["checkpoints"]["fp16"] != policy["model_id"]
            or plan["release_sha256"] != policy["tv2_version_sha256"] or plan["prompt_hash"] != policy["prompt_hash"]
            or compute_prompt_hash(cfg) != plan["prompt_hash"] or len(items) != 20 or sorted(set(ids)) != ids
            or any(i["split"] != "dev" or i["condition"] != "clean" for i in items)
            or digest(ids) != plan["item_ids_sha256"] or digest(ids) != ID_DIGEST
            or len(plan["prompt_lengths"]) != len(items) or sum(plan["prompt_lengths"]) != 5345):
        raise ValueError("Unexpected model, protocol or frozen benchmark prompt IDs")
    refs = plan["checkpoints"]
    if len(refs) != 9 or len({ref["run_id"] for ref in refs.values()}) != 9:
        raise ValueError("Need nine different production checkpoints")
    for seed in (17, 42, 2026):
        for label, method in METHODS.items():
            ref = refs[f"{label}{seed}"]
            if (ref["method"] != method or ref["seed"] != seed or ref["audit"]["trial_run"] is not False
                    or ref["audit"]["synthetic_run"] is not False or ref["audit"]["selected_useful_tokens"] != 65536
                    or not ref["checkpoint_files_sha256"].get("model.safetensors")):
                raise ValueError(f"Unexpected checkpoint {label}{seed}")


def locate(inputs, plan):
    """Find by run identity, so a trial, failed attempt or reports-only ZIP cannot substitute."""
    wanted = {plan["checkpoints"][c]["run_id"]: c for c in MODELS if c != "F"}
    found = {}
    for path in sorted(inputs.rglob("run_meta.json")):
        checkpoint = path.parent / "checkpoint"
        if not (checkpoint / "model.safetensors").is_file():
            continue
        meta = read(path)
        code = wanted.get(meta.get("run_id"))
        if not code or meta.get("status") != "complete":
            continue
        ref = plan["checkpoints"][code]
        if (code in found or any(meta.get(k) != v for k, v in ref.items())
                or meta.get("model_id") != plan["model"]["model_id"]
                or meta.get("model_revision") != plan["model"]["revision"]
                or not all(meta["reload_verification"].get(k) for k in
                           ("reload_verified", "finite_logits", "compressed_w4a16_verified"))):
            raise ValueError(f"Duplicate or changed handoff for {code}: {path}")
        found[code] = checkpoint
    missing = set(wanted.values()) - found.keys()
    if missing:
        raise FileNotFoundError(f"Thiếu {sorted(missing)}. Gắn Output TV3 tuần 2 có trọng số và run_meta.json.")
    return found


def identity(plan, code):
    method, seed = MODELS[code]
    ref = plan["checkpoints"].get(code, {})
    return dict(code=code, split="dev", test_evaluation="locked", config_id=method, seed=seed,
                model_id=plan["model"]["model_id"], model_revision=plan["model"]["revision"],
                quant_run_id=ref.get("run_id"), checkpoint_files_sha256=ref.get("checkpoint_files_sha256"),
                manifest_sha256=ref.get("manifest_sha256"), calibration_seed=seed or None,
                dtype="bfloat16" if seed else "float16", backend="transformers", attn_implementation="sdpa",
                synthetic_run=False, trial_run=False, device=DEVICE, plan_sha256=digest(plan),
                item_ids=[p["item_id"] for p in plan["prompts"]], prompt_hash=plan["prompt_hash"],
                num_prompts=20, warmup=3, num_runs=3, **plan["tokenizer"])


def positive(value):
    return type(value) in (float, int) and 0 < value < math.inf


def check_report(plan, code, report):
    """Reconstruct every timed run from per-prompt values, including actual generated lengths."""
    for k, v in identity(plan, code).items():
        if k not in report or report[k] != v:
            raise ValueError(f"{code}: wrong {k}")
    if (not report["gpu_uuid"] or not report["gpu"] or report["gpu"] == "CPU"
            or not positive(report["vram_after_load_mb"]) or not positive(report["load_seconds"])
            or not report["libraries"]["torch"] or not report["libraries"]["transformers"]
            or set(report["modes"]) != set(MODES)
            or report["prompt_tokens_sha256"] != TOKEN_DIGEST):
        raise ValueError(f"{code}: invalid GPU, prompt or timing metadata")
    quant = report["quantization_config"]
    if (code == "F" and quant is not None) or (code != "F" and
            (not quant or quant.get("quant_method") != "compressed-tensors" or quant.get("format") != "pack-quantized")):
        raise ValueError(f"{code}: wrong quantization backend")
    from eval.src.run_eval import validate_saved_rows
    examples = list(demo_items(plan))
    if len(report["demo"]) != len(examples):
        raise ValueError("Missing live demo")
    for item, row in zip(examples, report["demo"]):
        validate_saved_rows([row], [item], dict(report, condition=item["condition"]))
    for mode, (lo, hi) in MODES.items():
        m = report["modes"][mode]
        if ((m["min_new_tokens"], m["max_new_tokens"]) != (lo, hi) or len(m["runs"]) != 3
                or not 0 < m["peak_allocated_mb"] <= m["peak_reserved_mb"] < math.inf
                or m["peak_allocated_mb"] < report["vram_after_load_mb"] - .1 or len(m["samples"]) != 60):
            raise ValueError(f"{code}/{mode}: wrong measurement protocol")
        for idx, run in enumerate(m["runs"]):
            samples = m["samples"][20*idx:20*(idx+1)]
            if [s["item_id"] for s in samples] != report["item_ids"] or run["run"] != idx+1:
                raise ValueError("Prompt order or run number changed")
            times, totals, counts, speeds = [], [], [], []
            for s in samples:
                first, total, count = s["ttft_s"], s["total_s"], s["generated"]
                if (not positive(first) or not first < total < math.inf or type(count) != int
                        or not max(1, lo) <= count <= hi):
                    raise ValueError("Invalid per-prompt timing or length")
                times.append(first)
                totals.append(total)
                counts.append(count)
                if count > 1:
                    speeds.append((count-1)/(total-first))
            actual = dict(ttft_ms_mean=statistics.mean(times)*1000, ttft_ms_median=statistics.median(times)*1000,
                          generated_tokens_total=sum(counts), generated_tokens_mean=statistics.mean(counts),
                          generated_tokens_min=min(counts), generated_tokens_max=max(counts), wall_s=sum(totals),
                          throughput_tok_per_s=sum(counts)/sum(totals),
                          decode_tok_per_s=statistics.mean(speeds) if speeds else None)
            if any(run[k] != v for k, v in actual.items()):
                raise ValueError(f"{code}/{mode}: metrics differ from raw samples")


def measure_modes(generate, prompts, ids, device):
    from eval.src.bench import measure
    modes = {}
    for name, (lo, hi) in MODES.items():
        samples = []

        def record(tokens, lower, upper):
            first, total, count = generate(tokens, lower, upper)
            samples.append(dict(ttft_s=first, total_s=total, generated=count))
            return first, total, count

        mode = measure(record, prompts, warmup=3, runs=3, min_new=lo, max_new=hi, device=device)
        mode["samples"] = [dict(item_id=key, **s) for key, s in zip(ids*3, samples[3:], strict=True)]
        modes[name] = mode
    return modes


def gpu_info():
    import torch
    from eval.src.run_eval import library_versions
    if not torch.cuda.is_available():
        raise RuntimeError("Cần GPU CUDA. Trên Kaggle, chọn T4.")
    props = torch.cuda.get_device_properties(0)
    uuid = getattr(props, "uuid", None)
    if not uuid:
        first = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
        uuid = subprocess.check_output(["nvidia-smi", "-i", first, "--query-gpu=uuid",
                                        "--format=csv,noheader"], text=True).strip()
    return dict(gpu=props.name, gpu_uuid=str(uuid), gpu_vram_total_mb=props.total_memory/2**20,
                cuda=torch.version.cuda, libraries=library_versions(), python=platform.python_version())


def demo_items(plan):
    from eval.src.data_belebele import sha256_text
    q = next(r for r in plan["prompts"] if r["item_id"] == DEMO)
    for kind in VARIANTS:
        text = q["question" if kind == "clean" else "question_" + kind]
        yield dict(q, condition=kind, question=text, question_variant_hash=sha256_text(text))


def benchmark(plan, code, path, cfg):
    import torch
    from eval.src.bench import hf_generate_fn
    from eval.src.run_eval import load_model
    from eval.src.scoring import score_items
    env = gpu_info()
    expected = identity(plan, code)
    start = time.perf_counter()
    # load_model calls validate_handoff (packed W4A16 headers + hashes of the actual mounted files).
    tok, model, meta = load_model(cfg, expected["config_id"], str(path) if path else None, DEVICE)
    torch.cuda.synchronize(DEVICE)
    load_s = time.perf_counter() - start
    after = torch.cuda.memory_allocated(DEVICE) / 2**20
    for key in expected.keys() & meta.keys():
        if expected[key] != meta[key]:
            raise ValueError(f"{code}: loaded model differs in {key}")
    if model.config._attn_implementation != "sdpa" or any(p.device != torch.device(DEVICE) for p in model.parameters()):
        raise ValueError("Expected SDPA and all parameters on cuda:0")
    prompts = [encode_prompt(render_prompt(i, tok, cfg), tok, cfg["model"]["max_input_tokens"])[0]
               for i in plan["prompts"]]
    if digest(prompts) != TOKEN_DIGEST or list(map(len, prompts)) != plan["prompt_lengths"]:
        raise ValueError("The 20 prompts do not match the frozen Qwen token IDs")
    modes = measure_modes(hf_generate_fn(model, tok, DEVICE), prompts, expected["item_ids"], DEVICE)
    # The demo runs AFTER both timing modes. Batch size 1 can differ from the original batch of eight.
    demo = [score_items([q], model, tok, cfg, device=DEVICE, prompt_hash=plan["prompt_hash"],
                        config_id=expected["config_id"], seed=expected["seed"], condition=q["condition"])[0]
            for q in demo_items(plan)]
    result = {**expected, **meta, **env, "demo": demo, "modes": modes, "load_seconds": load_s,
              "timestamp_utc": datetime.now(timezone.utc).isoformat(), "vram_after_load_mb": after,
              "prompt_tokens_sha256": digest(prompts)}
    check_report(plan, code, result)
    return result


def name(code):
    return f"bench__{MODELS[code][0]}.json"


def compare(plan, reports):
    if set(reports) != set(MODELS):
        raise ValueError("Missing a production benchmark")
    rows = []
    for code in MODELS:
        r = reports[code]
        check_report(plan, code, r)
        for key in ("gpu", "gpu_uuid", "libraries", "cuda", "python", "gpu_vram_total_mb"):
            if r[key] != reports["F"][key]:
                raise ValueError(f"{key} changed between models. Start a new benchmark directory.")
        m = r["modes"]["forced"]
        runs = m["runs"]
        rows.append(dict(code=code, gpu=r["gpu"], dtype=r["dtype"], backend=r["backend"],
                         weights="FP16" if code == "F" else "compressed-tensors W4A16",
                         load_seconds=r["load_seconds"], after_load_mib=r["vram_after_load_mb"],
                         peak_allocated_mib=m["peak_allocated_mb"], peak_reserved_mib=m["peak_reserved_mb"],
                         ttft_ms=statistics.mean(x["ttft_ms_mean"] for x in runs),
                         decode_tok_s=statistics.mean(x["decode_tok_per_s"] for x in runs),
                         tokens=sum(x["generated_tokens_total"] for x in runs),
                         natural_tokens=sum(x["generated_tokens_total"] for x in r["modes"]["natural"]["runs"]),
                         timed_forced_seconds=sum(x["wall_s"] for x in runs)))
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def verify_zip(plan, archive, dest=None):
    """Accept only known, bounded members and reconstruct TV4's table instead of trusting the CSV."""
    with ZipFile(archive) as z:
        def member(key):
            if z.namelist().count(key) != 1 or z.getinfo(key).file_size > 2_000_000:
                raise ValueError(f"Missing, oversized or duplicate result: {key}")
            return z.read(key)
        reports = {code: json.loads(member(name(code))) for code in MODELS}
        csv_text = compare(plan, reports)
        progress = json.loads(member("progress.json"))
        if (member("benchmark.csv") != csv_text.encode() or progress["status"] != "complete"
                or progress["plan_sha256"] != digest(plan) or progress["test_evaluation"] != "locked"
                or progress["completed"] != {k: digest(v) for k, v in reports.items()}):
            raise ValueError("Benchmark summary or progress differs from the measured runs")
        if dest:
            dest.mkdir(parents=True, exist_ok=True)
            for key in [name(c) for c in MODELS] + ["benchmark.csv", "progress.json"]:
                (dest / key).write_bytes(member(key))
    return csv_text


def run(plan, inputs, out):
    paths = locate(inputs, plan)
    out.mkdir(exist_ok=True, parents=True)
    progress = out / "progress.json"
    state = dict(plan_sha256=digest(plan), status="running", test_evaluation="locked", completed={})
    if progress.exists():
        state = read(progress)
        if state["plan_sha256"] != digest(plan) or state["test_evaluation"] != "locked":
            raise ValueError("Different session input. Use another output directory.")
    elif any(out.glob("bench__*.json")):
        raise FileExistsError("Untracked benchmark files. Use another output directory.")
    reports = {}
    for code in MODELS:
        target = out / name(code)
        log = out / f"{code}.log"
        if code not in state["completed"]:
            state.update(status="running", current=code)
            write_json(progress, state)
            print(f"Benchmark {code} · 20 dev prompts · test locked", flush=True)
            cmd = [sys.executable, "-u", "-m", "quant.week3", "--worker", code, "--output", str(out)]
            if code in paths:
                cmd += ["--checkpoint", str(paths[code])]
            with log.open("a", encoding="utf-8") as f:
                rc = subprocess.call(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
            if rc:
                state.update(status="interrupted")
                write_json(progress, state)
                raise RuntimeError(f"{code}: {log}\n{log.read_text(encoding='utf-8', errors='replace')[-2000:]}")
        report = read(target)
        check_report(plan, code, report)
        if code in state["completed"] and state["completed"][code] != digest(report):
            raise ValueError(f"{code}: edited results")
        if reports and any(reports["F"][k] != report[k] for k in ("gpu_uuid", "libraries", "cuda", "python")):
            raise ValueError("Different GPU or environment. Restart all four models in a new folder.")
        reports[code] = report
        state["completed"][code] = digest(report)
        write_json(progress, state)
    table = compare(plan, reports)
    (out/"benchmark.csv").write_text(table, encoding="utf-8", newline="\n")
    state.update(status="complete", current=None)
    write_json(progress, state)
    target = out.parent / (out.name + "_benchmark.zip")
    tmp = target.with_suffix(".tmp")
    with ZipFile(tmp, "w", ZIP_DEFLATED) as z:
        for filename in ["benchmark.csv", "progress.json", *map(name, MODELS), *(f"{c}.log" for c in MODELS)]:
            z.write(out / filename, filename)
        for filename in (PLAN_NAME, "SHA256SUMS", "costs.json", "checkpoints.csv", "demo_dev.csv", "packages.txt"):
            z.write(ROOT / filename, filename)
    verify_zip(plan, tmp)
    tmp.replace(target)
    print(table, target, file_digest(target))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inputs", type=Path, default=Path("/kaggle/input"))
    ap.add_argument("--output", type=Path, default=Path("/kaggle/working/tv3_week3"))
    ap.add_argument("--worker", choices=list(MODELS), help=argparse.SUPPRESS)
    ap.add_argument("--checkpoint", type=Path, help=argparse.SUPPRESS)
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()
    plan = read(ROOT / PLAN_NAME)
    cfg = load_config()
    check_plan(plan, cfg, read(ROOT / "configs/day14_protocol.json"))
    if args.check_only:
        print("20 clean dev prompts, F/C17/R17/S17. Test locked.")
    elif args.worker:
        if (args.worker == "F") != (args.checkpoint is None):
            raise ValueError("FP16 must use the pinned reference, AWQ requires a checkpoint")
        write_json(args.output / name(args.worker), benchmark(plan, args.worker, args.checkpoint, cfg))
    else:
        (ROOT / "packages.txt").write_text(subprocess.check_output(
            [sys.executable, "-m", "pip", "list", "--format=freeze"], text=True), encoding="utf-8")
        run(plan, args.inputs.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
