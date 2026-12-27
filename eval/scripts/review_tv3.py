"""Reconcile the original Kaggle Week 2 report with TV1/TV2 inputs, without loading weights."""
import argparse
import json
import math
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quant.week2 import (ORDER, PARQUET, check_predictions, compare_dev, digest, file_digest,
                         forecast, load_config, preflight, read_json, write_json)
from vi_typo_calib.data import NOISE_TYPES, VARIANTS, read_jsonl

# The original evaluator stored only the digest of the complete backend identity.
# Pin the input archive, omitted data_belebele.py hash and Qwen tokenizer identity.
ARCHIVE_SHA = "e4ba7a43541a5e82991475bd698c79de83d9950d5563ad1147342e33c274533d"
DATA_CODE = "f1de8289dfafb86a4ed626734d54d7e1307f874741744ff1255c37ae65607ef0"
VOCAB_SHA = "54a4e00eec5a8c5f40d137afdde38da75f4c46ffa802b509cb5fb2157b5a5b0d"
CURRENT = ROOT / "eval/results/current"


def require(condition, context):
    if not condition:
        raise ValueError(f"TV3 report mismatch: {context}")


def recover_backend(meta, quant, cfg, code):
    """Only expose fields that reproduce the archived execution digest exactly."""
    keys = ("model_id", "model_revision", "checkpoint_path", "backend", "dtype", "quantization_config",
            "synthetic_run", "chat_template_sha256", "quant_run_id", "trial_run")
    extra = dict(tokenizer_class="Qwen2TokenizerFast", tokenizer_vocab_sha256=VOCAB_SHA,
                 checkpoint_files_sha256=quant["checkpoint_files_sha256"], calibration_seed=quant["seed"])
    backend = {**{k: meta[k] for k in keys}, **extra}
    execution = digest(dict(model=cfg["model"], scoring=cfg["scoring"], batch_size=meta["batch_size"],
                            backend=backend, libraries=meta["libraries"], code=code))
    require(meta["execution_sha256"] == execution and meta["quant_run_id"] == quant["run_id"]
            and meta["seed"] == quant["seed"] and meta["config_id"] == quant["method"]
            and all(meta.get(k, v) == v for k, v in extra.items()), "execution_sha256 or AWQ identity")
    return {**meta, **extra, "recovered_from_execution_sha256": sorted(extra)}


def verify_ct08(ct, pf, cfg):
    layers = read_json(ROOT / "configs/tv1_week2.json")["ct08"]["input_layers_zero_based"]
    seeds = cfg["evaluation"]["seeds"]
    expected = {(s, k, i) for s in seeds for k in NOISE_TYPES for i in layers}
    require(ct["mode"] == "all" and ct["layers"] == layers and ct["model"] == cfg["model"]["model_id"]
            and ct["revision"] == cfg["model"]["revision"] and ct["data_sha256"] == pf["data_sha256"]
            and ct["prompt_hash"] == pf["prompt_hash"], "CT08 protocol")
    for name, group in ct["groups"].items():
        if name in NOISE_TYPES:
            require(group["sequences"] == pf["dev"][name] and group["data_sha256"] == pf["data_sha256"]
                    and 0 < group["selected_tokens"] < group["forwarded_tokens"], name)
        else:
            audit = pf["manifests"][name]
            require(group["sequences"] == audit["selected_sequences"]
                    and group["manifest_sha256"] == audit["manifest_sha256"]
                    and group["selected_tokens"] == group["forwarded_tokens"] == 65536, name)
    require(set(ct["groups"]) == set(ct["means"]) == set(NOISE_TYPES) | {
        m + str(s) for s in seeds for m in "RS"}, "CT08 groups")
    for row in ct["comparisons"]:
        seed, kind, layer = row["seed"], row["noise"], row["layer"]
        require((seed, kind, layer) in expected, "unexpected CT08 row")
        expected.remove((seed, kind, layer))

        def unit(name):
            v = np.asarray(ct["means"][name][str(layer)], dtype=np.float64)
            require(v.shape == (1536,) and np.isfinite(v).all() and (v >= 0).all() and v.any(), name)
            return v / np.linalg.norm(v)

        r, s = (unit(m + str(seed)) @ unit(kind) for m in "RS")
        require(all(math.isclose(row[k], v, rel_tol=0, abs_tol=1e-12)
                    for k, v in (("cosine_R", r), ("cosine_S", s), ("delta", s-r))), "CT08 cosine")
    require(not expected, "missing CT08 comparisons")


def verify_token_counts(src, ct, cfg):
    """Reproduce the question span masks on CPU. Load only the archived tokenizer."""
    from transformers import AutoTokenizer
    from quant.ct08 import load_split, question_tokens
    tok = AutoTokenizer.from_pretrained(ROOT / "outputs/week1/quant_trial/checkpoint",
                                        local_files_only=True, trust_remote_code=False)
    require(type(tok).__name__ == "Qwen2TokenizerFast" and digest(tok.get_vocab()) == VOCAB_SHA, "tokenizer")
    for kind in VARIANTS:
        dev = load_split(PARQUET, "dev", kind)
        samples = [question_tokens(item, tok, cfg) for item in dev]
        token_counts = {item["item_id"]: len(ids) for item, (ids, _) in zip(dev, samples, strict=True)}
        for path in src.glob(f"*__{kind}__dev.jsonl"):
            require({r["item_id"]: r["n_prompt_tokens"] for r in read_jsonl(path)} == token_counts, path)
        if kind in NOISE_TYPES:
            group = ct["groups"][kind]
            require(group["forwarded_tokens"] == sum(token_counts.values())
                    and group["selected_tokens"] == sum(sum(mask) for _, mask in samples), f"CT08 mask {kind}")


def review(source, inputs, out):
    cfg = load_config()
    jobs, pf = preflight(inputs)
    env = read_json(source / "environment.json")
    progress = read_json(source / "progress_manifest.json")
    require({**pf, "estimate": forecast(pf, [])} == read_json(source / "preflight.json"), "preflight")
    require(env["data"] == pf["data_sha256"] and env["prompt"] == pf["prompt_hash"]
            and env["protocol"] == pf["protocol_digest"], "environment")
    runs = progress["runs"]
    require(progress["status"] == "complete" and progress["test_evaluation"] == "locked"
            and progress["checked_dev_runs"] == 30 and [r["code"] for r in runs] == ORDER
            and progress["estimate"] == forecast(pf, runs), "progress")
    src = source / "per_item"
    require(len(list(src.iterdir())) == 90, "unexpected per_item contents")
    snapshots = {}
    for sub, count in (("gates/S17", 12), ("gates/S42", 21), ("", 30)):
        folder = source / sub
        qa = check_predictions(folder / "per_item", PARQUET, cfg, "dev")
        saved = read_json(folder / "qa_dev.json")
        require(qa["ok"] and saved["ok"] and qa["n_runs"] == saved["n_runs"] == count
                and [(x["check"], x["ok"]) for x in qa["checks"]] ==
                    [(x["check"], x["ok"]) for x in saved["checks"]], f"QA {count}")
        if sub:
            for f in (folder / "per_item").iterdir():
                require(file_digest(f) == file_digest(src / f.name), f.name)
        snapshots[str(count)] = len(qa["checks"])
    require(json.loads(json.dumps(compare_dev(src))) == read_json(source / "rs_dev.json"), "TV1 R/S")
    ct = read_json(source / "ct08_all.json")
    verify_ct08(ct, pf, cfg)
    verify_token_counts(src, ct, cfg)
    code = {k: env["code"][k] for k in ("run_eval.py", "scoring.py", "prompt.py")}
    code["data_belebele.py"] = DATA_CODE
    files = {name: source / name for name in ("environment.json", "preflight.json", "progress_manifest.json",
             "ct08_all.json", "qa_dev.json", "rs_dev.json")}
    score = ROOT / "outputs/week1/scoring/full/run.json"
    require(read_json(score)["run_id"] == pf["score_run_id"], "TV1 timing source")
    files["tv1_score_run.json"] = score
    for name in ("selections.csv", "overlap.csv"):
        files["tv1_" + name] = inputs.parent / "tv1" / name
    restored, weights = {}, set()
    for f in src.glob("fp16*"):
        require(file_digest(f) == file_digest(inputs / "fp16" / f.name), f.name)
    for job, run in zip(jobs, runs, strict=True):
        name = job["run_name"]
        # The report export flattened R42. Preserve its actual attempt when reconstructing the tree.
        rel = (Path(run["checkpoint"]).parent / "run_meta.json").as_posix()
        files[rel] = source / "quant" / name / "run_meta.json"
        q = read_json(files[rel])
        ident = {**job["identity"], "libraries": env["libraries"]}
        reload = q["reload_verification"]
        require(q["status"] == "complete" and q["audit"] == job["audit"]
                and q["run_id"] == run["run_id"] == digest(ident)
                and all(q[k] == v for k, v in ident.items())
                and run["manifest_sha256"] == q["manifest_sha256"] and run["tokens"] == 65536
                and run["sequences"] == q["selected_sequences"] and q["gpu"] == run["gpu"] == env["gpu"]
                and run["checkpoint"].startswith(f"quant/{name}/")
                and q["checkpoint_dir"].endswith("/" + run["checkpoint"])
                and all(reload[k] is True for k in ("reload_verified", "finite_logits", "compressed_w4a16_verified")),
                name)
        weights.add(q["checkpoint_files_sha256"]["model.safetensors"])
        seconds = 0
        for cond in VARIANTS:
            stem = f"{q['method']}__seed-{q['seed']}__{cond}__dev"
            for ext in (".meta.json", ".jsonl", ".csv"):
                require(file_digest(src / (stem+ext)) == file_digest(source / "dev" / name / (stem+ext)), stem)
            path = src / (stem + ".meta.json")
            meta = read_json(path)
            require(meta["trial_run"] is False and meta["synthetic_run"] is False
                    and meta["checkpoint_path"] == q["checkpoint_dir"]
                    and meta["quantization_config"] == reload["quantization_config"]
                    and meta["accuracy"] == run["dev_accuracy"][cond], stem)
            seconds += meta["elapsed_seconds"]
            restored[path.name] = {**recover_backend(meta, q, cfg, code), "source_meta_sha256": file_digest(path)}
        require(abs(seconds - run["dev_seconds"]) < .002 and all(run[r] == q[k] for r, k in (
            ("quant_seconds", "quantization_seconds"), ("peak_mib", "peak_vram_allocated_mb"),
            ("other_seconds", "non_quantization_seconds"), ("checkpoint_mib", "checkpoint_size_mb"))), name)
    require(len(weights) == 9, "duplicate weight hash")
    # Publish only after all source checks passed. Preserve prediction bytes, including CSV line endings.
    files.update({f"per_item/{f.name}": f for f in src.iterdir() if f.name not in restored})
    for name, p in files.items():
        dest = out / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(p.read_bytes())
    for name, meta in restored.items():
        write_json(out / "per_item" / name, meta)
    audit = dict(source_sha256=ARCHIVE_SHA, qa_checks_by_run_count=snapshots,
                 verified_execution_digests=len(restored), original_evaluator_sha256=code,
                 verified_awq_run_ids=len(jobs), distinct_reported_weight_hashes=len(weights),
                 checkpoint_bytes_in_archive=False, ct08_recomputed_comparisons=len(ct["comparisons"]),
                 verified_prompt_lengths=qa["n_runs"] // len(VARIANTS) * sum(pf["dev"].values()),
                 fp16_source="frozen dev subset of week 1", test_evaluation="locked")
    write_json(out / "review.json", audit)
    print(audit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--inputs", type=Path, default=ROOT / "outputs/week2/tv3/1a4acbe69b3dfe3f/week2_inputs")
    args = parser.parse_args()
    require(file_digest(args.archive) == ARCHIVE_SHA, "expected original Week 2 report ZIP")
    raw = ROOT / "outputs/week2" / ARCHIVE_SHA[:16]
    with ZipFile(args.archive) as z:
        z.extractall(raw)  # Only the byte-pinned, previously inspected archive.
    review(raw / "tv3_week2_reports", args.inputs, CURRENT)


if __name__ == "__main__":
    main()
