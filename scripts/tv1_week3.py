"""Week 3 TV1: compare R/S results on matched IDs and verify dev CT08.

Run python scripts/tv1_week3.py for the full dev matrix, or add --seed17-only
for F/C17/R17/S17. Rates and effects in JSON and rs_comparison.csv are fractions.
Only effects.csv converts accuracy differences to percentage points (pp).
"""

import argparse
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.src.paired_metrics import C, F, R, S, margins, paired_analysis, read_dev_tir, seed_summary
from eval.src.prompt import LABELS, compute_prompt_hash, load_config
from eval.src.stats_bootstrap import discover_completed_runs, draw_cluster_weights
from eval.src.week2_quality import tv3_handoffs
from scripts.tv1_compare_dev import compare_seed
from vi_typo_calib.data import NOISE_TYPES, VARIANTS, digest, file_digest, write_json

TV2 = ROOT / "data/tv2"
CURRENT = ROOT / "eval/results/current"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_scope(split, allow_test, cfg, policy):
    if split == "test" and not (allow_test and policy.get("test_authorized") is True
                                and cfg["evaluation"].get("allow_test_eval") is True):
        raise PermissionError("Test locked. Team authorization, evaluation config and --allow_test required.")
    if split not in ("dev", "test") or (split == "dev" and allow_test):
        raise ValueError("Select dev without --allow_test, or an authorized test split")


def verify_inputs(policy, cfg, parquet):
    gate = read(ROOT / "eval/results/diagnostics/day14_gate.json")
    spec = gate["frozen_protocol_spec"]
    plan = read(ROOT / "configs/tv1_week2.json")
    if not (gate["gate_passed"] and policy["methods"] == "confirmed"
            and policy["tv1_protocol_digest"] == digest(plan)
            and plan["calibration"]["awq_config_digest"] == digest(read(ROOT / "quant/config/awq_w4a16.json"))
            and policy["tv2_version_sha256"] == spec["tv2_version_sha256"] == file_digest(TV2 / "version.json")
            and read(TV2 / "version.json")["status"] == "frozen"
            and spec["tv2_active_manifest_sha256"] == file_digest(TV2 / "active_manifest.jsonl")
            and spec["manifest_refs_sha256"] == file_digest(TV2 / "week2_manifest_refs.json")
            and spec["parquet_sha256"] == file_digest(parquet)
            and policy["prompt_hash"] == spec["prompt_hash"] == compute_prompt_hash(cfg)
            and policy["revision"] == spec["model_revision"] == cfg["model"]["revision"]
            and policy["model_id"] == spec["model_id"] == cfg["model"]["model_id"]
            and policy["prompt_version"] == spec["prompt_version"] == cfg["prompt"]["prompt_version"]
            and policy["logprob_dtype"] == cfg["scoring"]["logprob_dtype"]
            and policy["primary_metric"] == "G" and policy["behavioral"]["include_in_G"] is False
            and spec["fp16_reference_seed"] == cfg["evaluation"]["fp16_reference_seed"]
            and policy["seeds"] == spec["seeds"] == cfg["evaluation"]["seeds"]
            and policy["tie_priority"] == list(LABELS) == cfg["scoring"]["labels"]
            and cfg["scoring"] == spec["scoring"]
            and policy["bootstrap"] == {**spec["bootstrap"], "percentiles": [2.5, 97.5]}):
        raise ValueError("Data, model, prompt or protocol differs from the day 14 record")
    return spec


def question_tir(split, items):
    if split == "dev":
        return read_dev_tir(TV2, items)
    # Compute only after authorization. Encode the question alone, without a chat template.
    from vi_typo_calib.week1 import FILES, Qwen

    path = ROOT / ".cache/raw/tokenizer.json"
    if file_digest(path) != FILES["tokenizer.json"][1]:
        raise ValueError("Tokenizer checksum mismatch")
    tok = Qwen(path)
    lengths = {r["item_id"]: len(tok.encode(r["question"])) for r in items["clean"]}
    changes = {}
    for kind in NOISE_TYPES:
        for row in items[kind]:
            n = lengths[row["item_id"]]
            changes[kind, row["item_id"]] = (len(tok.encode(row["question"])) - n) / n
    return pd.Series(changes), file_digest(path)


def verify_runs(metas, seeds, fp_seed, handoffs, model_id):
    expected = {(F, fp_seed, k) for k in VARIANTS}
    expected.update(product((C, R, S), seeds, VARIANTS))
    if not expected.issubset(metas):
        raise ValueError(f"Missing completed production runs: {sorted(expected - metas.keys())}")
    run_ids = {}
    for method, seed, kind in sorted(expected):
        meta = metas[method, seed, kind]
        if (meta["model_id"] != model_id or meta["dtype"] != ("float16" if method == F else "bfloat16")
                or meta["tv2_data_status"] != "frozen" or meta.get("synthetic_run") is not False
                or meta.get("trial_run") is not False):
            raise ValueError(f"Unverified run: {method}/{seed}/{kind}")
        if method == F:
            continue
        handoff = handoffs.get((method, seed))
        if (not handoff or meta["calibration_seed"] != seed or meta["quant_run_id"] != handoff[1]["run_id"]
                or meta["checkpoint_files_sha256"] != handoff[1]["checkpoint_files_sha256"]):
            raise ValueError(f"Checkpoint mismatch: {method}/{seed}/{kind}")
        run_ids[f"{method}.{seed}"] = meta["quant_run_id"]
    if len(set(run_ids.values())) != 3 * len(seeds):
        raise ValueError("Reused checkpoint across methods or seeds")
    return expected, run_ids


def compare_cases(tables, items, tir, seed, fp_seed):
    """Retain every noisy pair, including both-wrong answer changes and ties."""
    maps = {kind: {i["item_id"]: i for i in group} for kind, group in items.items()}
    rows = []
    for kind in NOISE_TYPES:
        ids = sorted(maps[kind])
        frame = pd.DataFrame(index=pd.Index(ids, name="item_id"))
        frame["seed"] = seed
        frame["condition"] = kind
        for col in ("split", "passage_id", "answer", "link", *(f"choice_{l}" for l in LABELS)):
            frame[col] = [maps[kind][i][col] for i in ids]
        frame["question"] = [maps["clean"][i]["question"] for i in ids]
        frame["noisy_question"] = [maps[kind][i]["question"] for i in ids]
        frame["tir"] = tir.loc[kind].loc[ids]
        for name, method, b in (("F", F, fp_seed), ("R", R, seed), ("S", S, seed)):
            for condition, suffix in (("clean", "_clean"), (kind, "")):
                df = tables[method, b, condition].loc[ids]
                if not df["answer"].equals(frame["answer"]) or not df["passage_id"].equals(frame["passage_id"]):
                    raise ValueError(f"Pair mismatch: {method}/{b}/{condition}")
                key = name + suffix
                frame[key + "_pred"] = df.pred
                frame[key + "_margin"], frame[key + "_gamma"] = margins(df)
                for label in LABELS:
                    frame[key + "_logp_" + label] = df["logp_" + label]
                frame[key + "_gold_logp"] = df[[f"logp_{l}" for l in LABELS]].to_numpy()[
                    np.arange(len(ids)), [LABELS.index(a) for a in df.answer]]
        frame["F_margin_drop"] = frame.F_clean_margin - frame.F_margin
        for suffix in ("_clean", ""):
            r, s = frame["R" + suffix + "_pred"], frame["S" + suffix + "_pred"]
            frame["outcome" + suffix] = np.select(
                [r == s, s == frame.answer, r == frame.answer],
                ["same", "only_S", "only_R"], default="both_wrong_different")
        rows.append(frame.reset_index())
    return pd.concat(rows, ignore_index=True)


def clean_contrast(tables, seeds, weights):
    """S minus R on every clean item, using the same sorted passage draws as G."""
    effects = {}
    for seed in seeds:
        r, s = tables[R, seed, "clean"], tables[S, seed, "clean"]
        if not r[["passage_id", "answer"]].equals(s[["passage_id", "answer"]]):
            raise ValueError("Unpaired clean predictions")
        diff = s.correct.astype(int) - r.correct.astype(int)
        clusters = diff.groupby(r.passage_id, sort=True).agg(["sum", "size"])
        effects[seed] = np.r_[diff.mean(), (weights @ clusters["sum"].to_numpy())
                              / (weights @ clusters["size"].to_numpy())]
    return seed_summary(effects)


def evidence_rows(paired, clean, split, clean_n):
    """Keep units explicit and separate the single primary effect from diagnostics."""
    def row(kind, hypothesis, metric, stats, unit="pp"):
        factor = 100 if unit == "pp" else 1
        values = {key: stats[key] * factor if stats.get(key) is not None else None
                  for key in ("point", "ci95_low", "ci95_high", "sample_sd")}
        lo, hi = values["ci95_low"], values["ci95_high"]
        sign = ("undefined" if lo is None or hi is None else "positive" if lo > 0
                else "negative" if hi < 0 else "includes_zero")
        # G has two equally weighted denominators. It is not a pooled item accuracy.
        n = clean_n if kind == "clean" else paired["by_error"].get(kind, {}).get("n_pairs")
        return dict(split=split, condition=kind, n_items=n, hypothesis=hypothesis, metric=metric,
                    primary=metric == "G", unit=unit, **values, ci_sign=sign,
                    undefined_draws=stats["undefined_draws"])

    for kind, section in paired["by_error"].items():
        h = "H1a" if kind == "strip_diacritics" else ""
        yield row(kind, h, "F_margin_drop", section["H1a_margin_drop"], "nat")
        yield row(kind, "H1b", "spearman", section["H1b_spearman"], "rho")
        yield row(kind, "H2", "D_C_minus_D_F", section["H2_D_C_minus_D_F"])
        for name in ("D_C_minus_D_R", "G_T", "B_T"):
            yield row(kind, "", name, section[name])
    yield row("clean", "", "S_minus_R", clean)
    if paired["G"] is not None:
        yield row("both_noises", "H3", "G", paired["G"])


def compare_ct08(raw, policy, spec, refs):
    """Recompute every cosine from the saved FP16 channel means on dev."""
    layers = read(ROOT / "configs/tv1_week2.json")["ct08"]["input_layers_zero_based"]
    if (raw["mode"] != "all" or raw["model"] != policy["model_id"] or raw["revision"] != policy["revision"]
            or raw["layers"] != layers or raw["prompt_hash"] != policy["prompt_hash"]
            or raw["data_sha256"] != spec["parquet_sha256"]):
        raise ValueError("CT08 model, data, layers or prompt mismatch")
    expected = set(product(policy["seeds"], NOISE_TYPES, layers))
    observed = {(r["seed"], r["noise"], r["layer"]) for r in raw["comparisons"]}
    if observed != expected or len(expected) != len(raw["comparisons"]):
        raise ValueError("Missing or duplicate CT08 comparisons")

    def unit(group, layer):
        vec = np.array(raw["means"][group][str(layer)], dtype=float)
        if vec.shape != (1536,) or not np.isfinite(vec).all() or (vec < 0).any():
            raise ValueError("Invalid CT08 channel means")
        norm = np.linalg.norm(vec)
        return vec / norm if norm else None

    for seed in policy["seeds"]:
        for name, method in (("R", R), ("S", S)):
            group = raw["groups"][f"{name}{seed}"]
            ref = refs[f"{method}.seed-{seed}"]
            if (group["selected_tokens"] != 65536 or group["forwarded_tokens"] != 65536
                    or group["sequences"] != ref["sequences"]
                    or group["manifest_sha256"] != ref["manifest_sha256"]):
                raise ValueError("CT08 calibration mismatch")
    for kind in NOISE_TYPES:
        group = raw["groups"][kind]
        if (group["sequences"] != spec["active_counts"]["dev"][kind]
                or group["data_sha256"] != raw["data_sha256"]
                or not 0 < group["selected_tokens"] <= group["forwarded_tokens"]):
            raise ValueError("CT08 dev mask or sample mismatch")
    results = []
    for row in raw["comparisons"]:
        b, k, layer = row["seed"], row["noise"], row["layer"]
        target = unit(k, layer)
        scores = {}
        for method in "RS":
            v = unit(f"{method}{b}", layer)
            scores["cosine_" + method] = None if v is None or target is None else float(v @ target)
        scores["delta"] = None if None in scores.values() else scores["cosine_S"] - scores["cosine_R"]
        for key, value in scores.items():
            if (row[key] is None) != (value is None) or (value is not None and not np.isclose(
                    value, row[key], rtol=0, atol=1e-12)):
                raise ValueError(f"CT08 cosine mismatch: {b}/{k}/{layer}")
        results.append(dict(split="dev", seed=b, condition=k, layer=layer, **scores))
    return pd.DataFrame(results)


def calibration_rows(comparison, ct08, refs):
    """Join by seed and error only. Wikipedia and Belebele do not share item IDs."""
    groups = pd.read_csv(CURRENT / "tv1_selections.csv").set_index(
        ["method", "seed", "variant"], verify_integrity=True)
    overlap = pd.read_csv(CURRENT / "tv1_overlap.csv")
    overlap = overlap[(overlap.method_a == R) & (overlap.method_b == S)
                      & (overlap.seed_a == overlap.seed_b)].set_index(["seed_a", "variant"], verify_integrity=True)
    for pair in comparison:
        seed, kind = pair["seed"], pair["condition"]
        common = overlap.loc[seed, kind]
        row = dict(seed=seed, condition=kind, shared_ids=common.shared, jaccard=common.jaccard)
        for name, method, n in (("R", R, common.n_a), ("S", S, common.n_b)):
            group = groups.loc[method, seed, kind]
            counts = refs[f"{method}.seed-{seed}"]["counts"]
            if (group.n != n or group.n != counts[VARIANTS.index(kind)] or group.tokens != 16384
                    or overlap.loc[(seed, "clean"), "shared"] != counts[0]
                    or (method == S and group.in_top != group.n)):
                raise ValueError(f"Calibration summary mismatch for {method}/{seed}/{kind}")
            for field in ("n", "in_top", "prefix_tokens_mean", "density_mean", "trimmed_sequences",
                          "sensitivity_min", "sensitivity_median", "sensitivity_mean", "sensitivity_max"):
                row[f"{name}_{field}"] = group[field]
        for layer in ct08[(ct08.seed == seed) & (ct08.condition == kind)].itertuples():
            row[f"ct08_delta_layer_{layer.layer}"] = layer.delta
        yield {**row, "G_T_dev": pair["G_T"], "B_T_dev": pair["B_T"]}


def analyze(results, output, *, split="dev", preview=False, allow_test=False):
    policy = read(ROOT / "configs/day14_protocol.json")
    cfg = load_config()
    check_scope(split, allow_test, cfg, policy)
    parquet = ROOT / cfg["data"]["parquet"]
    spec = verify_inputs(policy, cfg, parquet)
    seeds = [17] if preview else policy["seeds"]
    fp_seed = spec["fp16_reference_seed"]
    tables, metas, items = discover_completed_runs(results, parquet, cfg, split=split)
    keys, run_ids = verify_runs(metas, seeds, fp_seed, tv3_handoffs(CURRENT, seeds), policy["model_id"])
    tables = {key: tables[key] for key in sorted(keys)}
    if {k: len(v) for k, v in items.items()} != spec["active_counts"][split]:
        raise ValueError("Day 14 denominators changed")
    tir, tir_source = question_tir(split, items)
    boot = policy["bootstrap"]
    n_passages = len({i["passage_id"] for i in items["clean"]})
    weights = draw_cluster_weights(n_passages, boot["n_boot"], boot["seed"])
    paired = paired_analysis(tables, items, weights, fp_seed, seeds, tir)
    clean = clean_contrast(tables, seeds, weights)
    if preview:
        paired["G"] = None
    cases = pd.concat([compare_cases(tables, items, tir, s, fp_seed) for s in seeds], ignore_index=True)
    by_seed, comparison = {}, []
    for seed in seeds:
        by_seed[seed] = compare_seed(*[
            {k: tables[method, seed, k].correct.to_dict() for k in VARIANTS} for method in (R, S)])
        for kind in NOISE_TYPES:
            subset = cases[(cases.seed == seed) & (cases.condition == kind)]
            metrics = by_seed[seed][kind]
            winners = subset[subset.outcome.isin(["only_R", "only_S"])]
            comparison.append(dict(
                split=split, seed=seed, condition=kind, **metrics,
                clean_delta=metrics["clean_S"] - metrics["clean_R"],
                same_winner_clean=int((winners.outcome_clean == winners.outcome).sum()),
                same_prediction_clean=int((winners.outcome_clean == "same").sum()),
                both_wrong_different_clean=int((winners.outcome_clean == "both_wrong_different").sum()),
                opposite_winner_clean=int((winners.outcome_clean.isin(["only_R", "only_S"])
                                           & (winners.outcome_clean != winners.outcome)).sum())))
            for side in ("R", "S"):
                count = int((subset.outcome == "only_" + side).sum())
                if metrics[f"only_{side}_correct"] != count:
                    raise ValueError("Incorrect R/S disagreement count")
            for metric in ("G_T", "B_T"):
                value = paired["by_error"][kind][metric]["per_seed"][str(seed)]
                if not np.isclose(metrics[metric], value, atol=1e-12, rtol=0):
                    raise ValueError(f"Paired result differs for {metric}, {kind}, {seed}")

    report = dict(split=split, preview=preview, seeds=seeds, protocol=policy["protocol_version"],
                  data_sha256=spec["parquet_sha256"], prompt_hash=policy["prompt_hash"],
                  model_revision=policy["revision"], bootstrap=boot, quant_run_ids=run_ids,
                  tir_source_sha256=tir_source, n_runs=len(tables), n_predictions=sum(map(len, tables.values())),
                  prediction_sha256={f"{m}.{s}.{k}": metas[m, s, k]["jsonl_sha256"] for m, s, k in tables},
                  rs=by_seed, clean_S_minus_R=clean, paired=paired)
    if split == "dev":
        refs = read(TV2 / "week2_manifest_refs.json")
        scoring = read(CURRENT / "tv1_score_run.json")
        plan = read(ROOT / "configs/tv1_week2.json")["calibration"]
        if (scoring["status"] != "complete" or scoring["synthetic_run"]
                or scoring["config"] != read(ROOT / "configs/tv1_week1.json")
                or scoring["run_id"] != refs["score_run_id"] or scoring["run_id"] != plan["score_run_id"]
                or scoring["scores_sha256"] != plan["scores_sha256"]):
            raise ValueError("Unexpected calibration score run")
        ct08 = compare_ct08(read(CURRENT / "ct08_all.json"), policy, spec, refs["runs"])
        calibration = pd.DataFrame(calibration_rows(comparison, ct08, refs["runs"]))
        report["calibration"] = dict(score_run_id=scoring["run_id"], scores_sha256=scoring["scores_sha256"],
                                     scoring_seconds=sum(s["scoring_seconds"] for s in scoring["sessions"]),
                                     selections_sha256=file_digest(CURRENT / "tv1_selections.csv"),
                                     overlap_sha256=file_digest(CURRENT / "tv1_overlap.csv"))
        report["ct08_sha256"] = file_digest(CURRENT / "ct08_all.json")
    directory = output / (split + ("_seed17" if preview else ""))
    directory.mkdir(exist_ok=True, parents=True)
    if split == "dev":
        ct08[ct08.seed.isin(seeds)].to_csv(directory / "ct08_dev.csv", index=False, lineterminator="\n")
        calibration.to_csv(directory / "calibration_dev.csv", index=False, lineterminator="\n")
    pd.DataFrame(comparison).to_csv(directory / "rs_comparison.csv", index=False, lineterminator="\n")
    pd.DataFrame(evidence_rows(paired, clean, split, len(items["clean"]))).to_csv(
        directory / "effects.csv", index=False, lineterminator="\n")
    cases.to_csv(directory / "rs_pairs.csv", index=False, lineterminator="\n")
    cases[(cases.seed == 17) & cases.outcome.isin(["only_R", "only_S"])].to_csv(
        directory / "rs17_disagreements.csv", index=False, lineterminator="\n")
    write_json(directory / "summary.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=CURRENT / "per_item")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/week3/tv1")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--allow_test", action="store_true")
    parser.add_argument("--seed17-only", action="store_true", help="First-round preview, no aggregate G")
    args = parser.parse_args()
    try:
        result = analyze(args.results, args.output, split=args.split, preview=args.seed17_only,
                         allow_test=args.allow_test)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps({k: result[k] for k in ("split", "seeds", "n_predictions", "n_runs")}
                     | {"G": result["paired"]["G"]}, indent=2))
