"""Frozen week 3 scope, checkpoint identity and cumulative evaluation checks."""
from math import isclose

import pandas as pd

from eval.scripts.reload_tv4 import verify_execution
from eval.src import behavioral, qa_checks, stats_bootstrap, week2_quality
from eval.src.data_belebele import CONDITIONS, check_dataset, load_split
from eval.src.paired_metrics import C, F, R, S
from eval.src.prompt import compute_prompt_hash
from eval.src.run_eval import run_key
from scripts.tv1_week3 import CURRENT, ROOT, TV2, check_scope, read, verify_inputs, verify_runs
from vi_typo_calib.data import digest, file_digest

POLICY = ROOT / "configs/day14_protocol.json"
SEEDS = (17, 42, 2026)
AUX = {"F": (F, 0), "C17": (C, 17), "R17": (R, 17), "S17": (S, 17)}


def stages(through):
    return list(SEEDS[:SEEDS.index(through) + 1])


def models(seed):
    if seed not in SEEDS:
        raise ValueError(f"Unknown calibration seed {seed}")
    return list(AUX.values()) if seed == 17 else [(method, seed) for method in (C, R, S)]


def preflight(cfg, split="dev", allow_test=False):
    """Fail before loading a split or model. The archived day-14 gate is evidence, not approval."""
    policy = read(POLICY)
    check_scope(split, allow_test, cfg, policy)
    ev = cfg["evaluation"]
    if split == "test" and ev.get("active_split") != "test":
        raise PermissionError("The team has not activated the test split")
    parquet = ROOT / cfg["data"]["parquet"]
    spec = verify_inputs(policy, cfg, parquet)
    if (cfg["protocol_version"] != spec["protocol_version"] or cfg["benchmark"] != spec["benchmark"]
            or ev["config_ids"] != spec["config_ids"] or ev["conditions"] != list(CONDITIONS)
            or cfg["checkpoints"]["fp16"] != policy["model_id"] or ROOT / cfg["data"]["tv2_dir"] != TV2
            or cfg["model"]["attn_implementation"] != "sdpa" or cfg["model"]["padding_side"] != "left"
            or cfg["model"]["max_input_tokens"] != 2048 or cfg["model"]["dtype"] != "float16"
            or file_digest(TV2 / "test.jsonl") != spec["tv2_test_jsonl_sha256"]
            or file_digest(TV2 / "test_manifest.jsonl") != spec["tv2_test_manifest_sha256"]):
        raise ValueError("Week 3 configuration differs from the frozen protocol")
    check_dataset(parquet, TV2)
    behavioral.load_groups(policy)
    refs = week2_quality.tv3_handoffs(CURRENT, list(SEEDS))
    if len(refs) != 9 or len({meta["run_id"] for _, meta in refs.values()}) != 9:
        raise ValueError("Expected nine distinct TV3 handoffs")
    return policy, spec, refs


def checkpoints(inputs, required, refs):
    """Resolve read-only Kaggle paths by identity. load_model verifies the actual weight files."""
    wanted = {key for key in required if key[0] != F}
    found = {}
    for path in sorted(inputs.rglob("run_meta.json")):
        folder = path.parent / "checkpoint"
        if not (folder / "model.safetensors").is_file():
            continue
        meta = read(path)
        key = meta.get("method"), meta.get("seed")
        if key not in wanted or meta.get("run_id") != refs[key][1]["run_id"]:
            continue
        if any(meta.get(k) != refs[key][1][k] for k in
               ("status", "manifest_sha256", "checkpoint_files_sha256", "quantization", "audit")):
            raise ValueError(f"Changed AWQ handoff: {path}")
        if key in found:
            raise ValueError(f"Duplicate mounted checkpoint: {key}")
        found[key] = folder
    if wanted - found.keys():
        raise FileNotFoundError(f"Attach TV3 Output with weights for {sorted(wanted - found.keys())}")
    return found


def verify_backend(meta, method, seed, cfg, refs):
    ref = read(CURRENT / "per_item" / (run_key(S, 17, "clean", "dev") + ".meta.json"))
    if (meta.get("synthetic_run") is not False or meta.get("trial_run") is not False
            or meta["model_id"] != cfg["model"]["model_id"] or meta["model_revision"] != cfg["model"]["revision"]
            or meta["dtype"] != ("float16" if method == F else "bfloat16")
            or any(meta[k] != ref[k] for k in ("tokenizer_vocab_sha256", "chat_template_sha256"))):
        raise ValueError(f"Unverified model or tokenizer for {method}/{seed}")
    if method == F:
        if seed != 0 or meta["checkpoint_path"] != cfg["model"]["model_id"] or meta.get("quant_run_id") is not None:
            raise ValueError("Unexpected FP16 reference")
    else:
        target = refs[method, seed][1]
        if (meta["calibration_seed"] != seed or meta["quant_run_id"] != target["run_id"]
                or meta["checkpoint_files_sha256"] != target["checkpoint_files_sha256"]):
            raise ValueError(f"Wrong checkpoint for {method}/{seed}")


def stage_hashes(results, through):
    """Bind the next stage to the exact per-item evidence checked at the previous one."""
    hashes = {}
    for stage in stages(through):
        for method, seed in models(stage):
            for kind in CONDITIONS:
                stem = run_key(method, seed, kind, "test")
                for suffix in (".jsonl", ".csv", ".meta.json"):
                    hashes[stem + suffix] = file_digest(results / (stem + suffix))
    return hashes


def validate_matrix(results, cfg, spec, refs, split, through):
    parquet = ROOT / cfg["data"]["parquet"]
    qa = qa_checks.run(results, parquet, cfg, split)
    if not qa["ok"]:
        raise ValueError([c for c in qa["checks"] if not c["ok"]][:4])
    tables, metas, items = stats_bootstrap.discover_completed_runs(results, parquet, cfg, split=split)
    keys, ids = verify_runs(metas, stages(through), spec["fp16_reference_seed"], refs, spec["model_id"])
    if keys != set(metas) or qa["n_runs"] != len(keys) or len(list(results.glob("*.meta.json"))) != len(keys):
        raise ValueError("Unexpected runs, split or stage in per_item")
    counts = {kind: len(rows) for kind, rows in items.items()}
    if counts != spec["active_counts"][split] or qa["common_ids_across_conditions"] != (175 if split == "dev" else 701):
        raise ValueError("Incorrect denominators or common IDs")
    for key, m in metas.items():
        method, seed, kind = key
        table = tables[key]
        if (m["n_items"] != len(table) or m["item_ids_sha256"] != digest(table.index.tolist())
                or m["n_truncated"] != 0 or not isclose(m["accuracy"], table.correct.mean(), rel_tol=0, abs_tol=1e-12)):
            raise ValueError(f"Invalid run summary: {key}")
        if split == "test":
            verify_backend(m, method, seed, cfg, refs)
            verify_execution(m)
            if (m["protocol_version"] != spec["protocol_version"] or not m["device"].startswith("cuda")
                    or m["batch_size"] != cfg["scoring"]["batch_size"] or m["padding_side"] != cfg["model"]["padding_side"]
                    or m["max_input_tokens"] != cfg["model"]["max_input_tokens"]
                    or not table.n_prompt_tokens.between(1, m["max_input_tokens"]).all()):
                raise ValueError(f"Unexpected execution parameters: {key}")
    return dict(split=split, seeds=stages(through), runs=len(keys), predictions=sum(map(len, tables.values())),
                counts=counts, common_ids=qa["common_ids_across_conditions"], checkpoints=ids,
                qa_checks=len(qa["checks"]), prompt_hash=compute_prompt_hash(cfg),
                policy_sha256=file_digest(POLICY), parquet_sha256=file_digest(parquet))


def transitions(pairs):
    """Independent counts for comparison with TV2's transitions.csv."""
    keys = ["config_id", "seed", "condition"]
    if pairs.duplicated(keys + ["item_id"]).any() or pairs.tir.isna().any():
        raise ValueError("Duplicate pairs or missing question TIR")
    rows = []
    for key, group in pairs.groupby(keys):
        clean = group.clean_pred == group.answer
        noisy = group.noisy_pred == group.answer
        same = group.clean_pred == group.noisy_pred
        rows.append(dict(zip(keys, key), pairs=len(group), passages=group.passage_id.nunique(),
                         clean_correct=clean.sum(), noisy_correct=noisy.sum(), same=same.sum(),
                         lost=(clean & ~noisy).sum(), gained=(~clean & noisy).sum(),
                         other_wrong=(~same & ~clean & ~noisy).sum(),
                         margin_down_same=(same & (group.margin_drop > 0)).sum()))
    return pd.DataFrame(rows)


def paired_effects(transitions, paired, seeds):
    """Recompute each S-R contrast from integer counts, including the matched clean baseline."""
    indexed = transitions.set_index(["condition", "config_id", "seed"], verify_integrity=True)
    records = []
    for kind, section in paired["by_error"].items():
        for seed in seeds:
            s, r = (indexed.loc[(kind, method, seed)] for method in (S, R))
            n = section["n_pairs"]
            clean = (s.clean_correct - r.clean_correct) / n
            noisy = (s.noisy_correct - r.noisy_correct) / n
            benefit = noisy - clean
            if (s.pairs != n or r.pairs != n
                    or not isclose(noisy, section["G_T"]["per_seed"][str(seed)], abs_tol=1e-12)
                    or not isclose(benefit, section["B_T"]["per_seed"][str(seed)], abs_tol=1e-12)):
                raise ValueError(f"Paired counts do not reconcile for {kind}/{seed}")
            records.append(dict(condition=kind, seed=seed, pairs=n, clean_S_minus_R=clean,
                                G_T=noisy, B_T=benefit))
    effects = pd.DataFrame(records)
    if paired["G"] and not isclose(effects.G_T.mean(), paired["G"]["point"], abs_tol=1e-12):
        raise ValueError("Primary estimate differs from the equal-weight mean")
    return effects


def verify_replay(results, folder, cfg, refs, counts):
    check = week2_quality.verify_reload_runs(results, folder, split="test", min_items=min(counts.values()))
    seen = {(r["config_id"], r["seed"], r["condition"]): r["n_reloaded_items"]
            for r in check["runs"] if r["ok"]}
    if (not check["all_ok"] or check["checked"] != 3
            or seen != {(S, 17, kind): n for kind, n in counts.items()}):
        raise ValueError(f"Independent S17 replay failed: {check}")
    for kind in counts:
        key = run_key(S, 17, kind, "test")
        meta = read(folder / f"{key}.meta.json")
        verify_backend(meta, S, 17, cfg, refs)
        verify_execution(meta)
        if (meta["condition"] != kind or meta["batch_size"] != cfg["scoring"]["batch_size"]
                or meta["csv_sha256"] != file_digest(folder / f"{key}.csv")):
            raise ValueError(f"Changed replay CSV: {key}")
    return check


def verify_bench(folder, cfg, refs):
    b = cfg["benchmark"]
    items = load_split(ROOT / cfg["data"]["parquet"], "dev", "clean", b["num_prompts"])
    hardware = set()
    if {p.name for p in folder.glob("bench__*.json")} != {f"bench__{m}.json" for m, _ in AUX.values()}:
        raise ValueError("Expected only F, C17, R17 and S17 benchmarks")
    for method, seed in AUX.values():
        rep = read(folder / f"bench__{method}.json")
        verify_backend(rep, method, seed, cfg, refs)
        forced = rep["modes"]["forced"]
        n = b["forced_new_tokens"]
        if (rep["config_id"] != method or rep["prompt_hash"] != compute_prompt_hash(cfg)
                or rep["item_ids"] != [i["item_id"] for i in items] or rep["num_prompts"] != len(items)
                or rep["warmup"] != b["warmup_prompts"] or rep["num_runs"] != b["num_runs"]
                or forced["min_new_tokens"] != n or forced["max_new_tokens"] != n
                or len(forced["runs"]) != b["num_runs"] or not rep["vram_after_load_mb"]
                or not forced["peak_allocated_mb"] or not rep["device"].startswith("cuda")
                or any(r["generated_tokens_total"] != len(items) * n or r["generated_tokens_min"] != n
                       or r["generated_tokens_max"] != n or not r["decode_tok_per_s"] or not r["ttft_ms_mean"]
                       for r in forced["runs"])):
            raise ValueError(f"Invalid forced benchmark for {method}")
        hardware.add((rep["gpu"], rep["device"], digest(rep["libraries"])))
    if len(hardware) != 1:
        raise ValueError("Benchmark hardware or software changed")
