"""TV4 week 3. Default: offline DEV rehearsal. Production commands require explicit approval."""
import argparse
import gc
import json
from pathlib import Path
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from eval.src import behavioral, bench, plot_results, run_eval, stats_bootstrap, week3
from eval.src.data_belebele import CONDITIONS, load_split
from eval.src.paired_metrics import F, S
from eval.src.prompt import compute_prompt_hash, load_config
from eval.src.week3 import AUX, CURRENT, SEEDS, TV2, read
from vi_typo_calib.data import digest, file_digest, write_json

DEFAULT = ROOT / "outputs/week3/tv4"


def analysis(results, dest, cfg, spec, refs, split, through):
    audit = week3.validate_matrix(results, cfg, spec, refs, split, through)
    stats = dest / "stats"
    out = stats if through == SEEDS[-1] else dest / f"preview-{through}"
    out.mkdir(parents=True, exist_ok=True)
    pairs = out / f"pairs__{split}.csv"
    rep = stats_bootstrap.run_bootstrap_analysis(
        results, ROOT / cfg["data"]["parquet"], cfg, split=split, seeds=audit["seeds"],
        paired_csv=pairs, n_boot=spec["bootstrap"]["n_boot"], boot_seed=spec["bootstrap"]["seed"])
    paired = rep["paired"]
    if (not rep["matrix_complete"] or (paired["G"] is not None) != (out == stats)
            or any("H1b_spearman" not in v for v in paired["by_error"].values())):
        raise ValueError("Unexpected stage, primary estimate or missing question TIR")
    df = pd.read_csv(pairs)
    transitions = week3.transitions(df)
    effects = week3.paired_effects(transitions, paired, audit["seeds"])
    if out != stats:
        paired.pop("preview_G", None)
    if split == "dev":
        pd.testing.assert_frame_equal(transitions, pd.read_csv(TV2 / "week3/transitions.csv"))
        saved = ROOT / "eval/results/stats"
        pd.testing.assert_frame_equal(df, pd.read_csv(saved / pairs.name), rtol=0, atol=1e-10)
        reference = read(saved / "bootstrap__dev.json")["paired"]
        for kind, section in paired["by_error"].items():
            for metric in ("H1a_margin_drop", "H1b_spearman", "H2_D_C_minus_D_F", "G_T", "B_T"):
                compare_estimate(section[metric], reference["by_error"][kind][metric])
        compare_estimate(paired["G"], reference["G"])
    transitions.to_csv(out / f"transitions__{split}.csv", index=False, lineterminator="\n")
    effects.to_csv(out / f"rs_effects__{split}.csv", index=False, lineterminator="\n")
    stem = out / f"bootstrap__{split}"
    write_json(stem.with_suffix(".json"), rep)
    stats_bootstrap.write_bootstrap_csv(stem.with_suffix(".csv"), rep)
    body = stats_bootstrap.render_bootstrap_markdown(rep)
    if out != stats:
        body = f"**Tạm thời, mới có seed {audit['seeds']}. Chưa kết luận H3.**\n\n" + body
    stem.with_suffix(".md").write_text(body, encoding="utf-8", newline="\n")
    audit.update(pairs=len(df), pairs_sha256=file_digest(pairs), bootstrap_sha256=file_digest(stem.with_suffix(".json")),
                 bootstrap=rep["bootstrap"], G=paired["G"])
    write_json(out / f"audit__{split}.json", audit)
    return audit


def compare_estimate(actual, expected):
    for key in ("point", "ci95_low", "ci95_high"):
        if not abs(actual[key] - expected[key]) <= 1e-10:
            raise ValueError(f"DEV {key} differs from week 2")


def figures(results, dest, split):
    return plot_results.generate_figures(
        dest / f"stats/bootstrap__{split}.json", bench_dir=dest / "bench", results_dir=results,
        out_dir=dest / "figures", tv1_score_run=CURRENT / "tv1_score_run.json",
        tv3_progress=CURRENT / "progress_manifest.json")


def auxiliary(folder, cfg, policy, refs, paths=None):
    """Store one atomic record per model. Always revalidate on resume and during import."""
    items = behavioral.load_groups(policy)
    summary, predictions = [], []
    for code, (method, seed) in AUX.items():
        path = folder / f"{code}.json"
        prompt_hash = compute_prompt_hash(cfg)
        identity = dict(config_id=method, seed=seed, prompt_hash=prompt_hash,
                        inputs_sha256=policy["behavioral"]["inputs_sha256"])
        if paths is not None and not path.exists():
            checkpoint = None if method == F else str(paths[method, seed])
            tok, model, meta = run_eval.load_model(cfg, method, checkpoint, "cuda:0")
            week3.verify_backend(meta, method, seed, cfg, refs)
            rows = behavioral.predict(items, model, tok, cfg, method, seed, "cuda:0")
            behavioral.summarize(rows, items, method, seed, prompt_hash)
            write_json(path, dict(**identity, backend=meta, rows=rows, rows_sha256=digest(rows),
                                  libraries=run_eval.library_versions(), time_utc=datetime.now(timezone.utc).isoformat()))
            del tok, model
            release()
        record = read(path)
        if (any(record[k] != v for k, v in identity.items()) or digest(record["rows"]) != record["rows_sha256"]):
            raise ValueError(f"Changed INV/DIR record {code}")
        week3.verify_backend(record["backend"], method, seed, cfg, refs)
        summary.extend(behavioral.summarize(record["rows"], items, method, seed, prompt_hash))
        predictions.extend(record["rows"])
    pd.DataFrame(summary).to_csv(folder / "summary.csv", index=False, lineterminator="\n")
    pd.DataFrame(predictions).to_csv(folder / "predictions.csv", index=False, lineterminator="\n")
    return len(predictions)


def release():
    import torch
    gc.collect()
    torch.cuda.empty_cache()


def score_models(models, paths, results, cfg, refs, replay=False):
    for method, seed in models:
        checkpoint = ["--checkpoint", str(paths[method, seed])] if method != F else []
        for kind in CONDITIONS:
            args = ["--config_id", method, "--seed", str(seed), "--condition", kind, "--split", "test",
                    "--device", "cuda:0", "--output_dir", str(results), "--allow_test", *checkpoint]
            if not replay:
                args.append("--resume")
            meta = run_eval.main(args)
            week3.verify_backend(meta, method, seed, cfg, refs)
            release()


def benchmark(paths, folder, cfg, refs):
    for method, seed in AUX.values():
        checkpoint = ["--checkpoint", str(paths[method, seed])] if method != F else []
        bench.main(["--config_id", method, "--device", "cuda:0", "--out-dir", str(folder), *checkpoint])
        release()
    week3.verify_bench(folder, cfg, refs)


def check_tokenizer(cfg):
    """Check the original tokenizer against all 352 saved DEV counts before spending GPU time."""
    from scripts.tv1_week3 import question_features, tokenize_questions
    items = {k: load_split(ROOT / cfg["data"]["parquet"], "dev", k) for k in CONDITIONS}
    counts, _ = question_features("dev", items)
    live, sha = tokenize_questions(items)
    pd.testing.assert_frame_equal(live.sort_index(), counts.sort_index(), atol=1e-12, rtol=0)
    return sha


def production(args, cfg, policy, spec, refs):
    dest = args.output
    results = dest / "per_item"
    if args.action in ("score", "benchmark", "replay"):
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("Production scoring requires the assigned Kaggle GPU")
    if args.action == "benchmark":
        paths = week3.checkpoints(args.inputs, AUX.values(), refs)
        benchmark(paths, dest / "bench", cfg, refs)
        return {"benchmarks": 4}
    if args.action != "score" or args.seed != 17:
        previous = week3.stages(args.seed)[-2] if args.action == "score" else SEEDS[-1]
        prev = read(dest / f"stage-{previous}.json")
        if (prev["seeds"] != week3.stages(previous)
                or prev["policy_sha256"] != file_digest(week3.POLICY)
                or prev["per_item_sha256"] != week3.stage_hashes(results, previous)):
            raise ValueError("Previous stage is missing or inconsistent")
    if args.action == "score":
        seed = args.seed
        sha = check_tokenizer(cfg)
        models = week3.models(seed)
        paths = week3.checkpoints(args.inputs, models, refs)
        score_models(models, paths, results, cfg, refs)
        count = auxiliary(dest / "behavioral", cfg, policy, refs, paths if seed == 17 else None)
        report = analysis(results, dest, cfg, spec, refs, "test", seed)
        report.update(behavioral_predictions=count, tokenizer_sha256=sha,
                      per_item_sha256=week3.stage_hashes(results, seed))
        write_json(dest / f"stage-{seed}.json", report)
        return report
    if args.action == "replay":
        week3.validate_matrix(results, cfg, spec, refs, "test", 2026)
        selected = [(S, 17)]
        folder = dest / "replay"
        paths = week3.checkpoints(args.inputs, selected, refs)
        score_models(selected, paths, folder, cfg, refs, replay=True)
        check = week3.verify_replay(results, folder, cfg, refs, spec["active_counts"]["test"])
        write_json(folder / "verification.json", check)
        return check
    # Recompute from individual predictions, not from previously exported aggregate tables.
    week3.verify_bench(dest / "bench", cfg, refs)
    replay = week3.verify_replay(results, dest / "replay", cfg, refs, spec["active_counts"]["test"])
    count = auxiliary(dest / "behavioral", cfg, policy, refs)
    report = analysis(results, dest, cfg, spec, refs, "test", 2026)
    figures(results, dest, "test")
    report.update(behavioral_predictions=count, replay=replay, benchmarks=4)
    write_json(dest / "report.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "dev", "score", "benchmark", "replay", "report"],
                        nargs="?", default="dev")
    parser.add_argument("--inputs", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--allow_test", action="store_true")
    args = parser.parse_args(argv)
    if (args.action == "score") != (args.seed is not None):
        parser.error("Use --seed only with score, one stage at a time")
    cfg = load_config()
    split = "dev" if args.action in ("check", "dev", "benchmark") else "test"
    policy, spec, refs = week3.preflight(cfg, split, args.allow_test)
    if args.action == "check":
        return dict(test_authorized=policy["test_authorized"], active_split=cfg["evaluation"]["active_split"],
                    allow_test_eval=cfg["evaluation"]["allow_test_eval"], checkpoints=len(refs),
                    expected_counts=spec["active_counts"], behavioral_inputs=policy["behavioral"]["inputs"])
    if args.action == "dev":
        results, dest = CURRENT / "per_item", args.output / "dev"
        report = analysis(results, dest, cfg, spec, refs, "dev", 2026)
        figures(results, dest, "dev")
        return report
    return production(args, cfg, policy, spec, refs)


if __name__ == "__main__":
    result = main()
    print(json.dumps({k: v for k, v in result.items() if k != "per_item_sha256"}, ensure_ascii=False, indent=2))
