"""CT09/CT10. One draw of passages shared across both errors, all models and seeds."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from eval.src.prompt import LABELS
from vi_typo_calib.data import NOISE_TYPES, file_digest

N_BOOT = 5000
BOOT_SEED = 2026
F, C, R, S = "fp16", "clean_random", "mixed_random", "mixed_sensitive"


def tokenize_questions(items, path=None):
    """Encode the question alone. Also exercised on dev against TV2's saved counts."""
    from vi_typo_calib.week1 import FILES, Qwen

    path = path or Path(__file__).resolve().parents[2] / ".cache/raw/tokenizer.json"
    if file_digest(path) != FILES["tokenizer.json"][1]:
        raise ValueError("Tokenizer checksum mismatch")
    tok = Qwen(path)
    lengths = {r["item_id"]: len(tok.encode(r["question"])) for r in items["clean"]}
    counts = []
    for kind in NOISE_TYPES:
        for row in items[kind]:
            key = row["item_id"]
            counts.append((kind, key, lengths[key], len(tok.encode(row["question"]))))
    frame = pd.DataFrame(counts, columns=["condition", "item_id", "clean_tokens", "noisy_tokens"])
    if (frame[["clean_tokens", "noisy_tokens"]] <= 0).any().any():
        raise ValueError("Empty question")
    frame["tir"] = (frame.noisy_tokens - frame.clean_tokens) / frame.clean_tokens
    return frame.set_index(["condition", "item_id"], verify_integrity=True), FILES["tokenizer.json"][1]


def read_dev_tir(tv2_dir, items):
    """Use TV2's question token counts only. Recompute model-dependent fields from predictions."""
    root = Path(tv2_dir)
    path = root / "week2/dev_tir.csv"
    audit = json.loads(path.with_name("audit.json").read_text(encoding="utf-8"))
    if (file_digest(path) != audit["sha256"][path.name]
            or file_digest(root / "active_manifest.jsonl") != audit["active_sha256"]):
        raise ValueError("TV2 dev TIR or active manifest changed. Refresh the TV2 audit.")
    data = pd.read_csv(path).set_index(["condition", "item_id"], verify_integrity=True)
    expected = {(kind, it["item_id"]): (it["passage_id"], it["answer"])
                for kind in NOISE_TYPES for it in items[kind]}
    actual = {i: (r.passage_id, r.gold) for i, r in data.iterrows()}
    if actual != expected or (data.clean_tokens <= 0).any() or (data.noisy_tokens <= 0).any():
        raise ValueError("TV2 TIR pairs differ from dev IDs, passages, labels or token counts")
    tir = (data.noisy_tokens - data.clean_tokens) / data.clean_tokens
    if not np.allclose(tir, data.tir, rtol=0, atol=1e-12):
        raise ValueError("Incorrect TIR for question tokens")
    return tir, audit["sha256"][path.name]


def weighted_spearman(x, y, weights):
    """Midranks after repeating each item by its passage multiplicity, including ties."""
    def centered_ranks(values):
        _, groups = np.unique(values, return_inverse=True)
        groups = groups.ravel()
        counts = np.zeros((len(weights), groups.max() + 1))
        np.add.at(counts.T, groups, weights.T)
        mid = counts.cumsum(axis=1) - counts / 2
        return mid[:, groups] - weights.sum(axis=1, keepdims=True) / 2

    a, b = centered_ranks(x), centered_ranks(y)
    scale = np.sqrt((weights * a**2).sum(axis=1) * (weights * b**2).sum(axis=1))
    return np.divide((weights * a * b).sum(axis=1), scale,
                     out=np.full(len(weights), np.nan), where=scale > 0)


def summary(values):
    """The first row is the original sample, followed by bootstrap replicates."""
    valid = values[1:][np.isfinite(values[1:])]
    lo, hi = np.quantile(valid, [0.025, 0.975]).tolist() if len(valid) else (None, None)
    return dict(point=float(values[0]) if np.isfinite(values[0]) else None,
                ci95_low=lo, ci95_high=hi, undefined_draws=len(values) - 1 - len(valid))


def seed_summary(series):
    values = np.stack(list(series.values()))
    return {**summary(values.mean(axis=0)),
            "per_seed": {str(s): float(v[0]) for s, v in series.items()},
            "sample_sd": float(values[:, 0].std(ddof=1)) if len(series) > 1 else None}


def margins(df):
    scores = df[[f"logp_{label}" for label in LABELS]].to_numpy(float)
    gold = np.array([LABELS.index(a) for a in df.answer])
    best = scores.max(axis=1)
    gamma = best - np.partition(scores, -2, axis=1)[:, -2]
    rows = np.arange(len(df))
    correct = scores[rows, gold].copy()
    scores[rows, gold] = -np.inf
    return correct - scores.max(axis=1), gamma


def paired_analysis(tables, items, weights, fp_seed, seeds, tir=None, csv_path=None):
    """Rows of weights refer to the sorted union of passage IDs, including clean-only passages."""
    passages = sorted({it["passage_id"] for group in items.values() for it in group})
    index = {p: i for i, p in enumerate(passages)}
    draws = np.vstack([np.ones(len(passages)), weights])
    report = {"n_passages": len(passages), "by_error": {}, "G": None}
    gains, exports = {}, []
    for kind in NOISE_TYPES:
        ids = sorted(it["item_id"] for it in items[kind])
        pids = {it["item_id"]: it["passage_id"] for it in items[kind]}
        w = draws[:, [index[pids[i]] for i in ids]]
        denominator = w.sum(axis=1)

        def rate(values):
            return np.divide(w @ values, denominator, where=denominator > 0,
                             out=np.full(len(w), np.nan))

        pairs = {}
        section = {"n_pairs": len(ids), "n_passages": len(set(pids.values())), "runs": {}}
        report["by_error"][kind] = section
        token_change = tir.loc[kind].loc[ids].to_numpy() if tir is not None else None
        for method, seed, cond in sorted(tables):
            if cond != kind or (method, seed, "clean") not in tables:
                continue
            if seed not in ([fp_seed] if method == F else seeds):
                continue
            clean = tables[method, seed, "clean"].loc[ids]
            noisy = tables[method, seed, kind].loc[ids]
            if not clean[["answer", "passage_id"]].equals(noisy[["answer", "passage_id"]]):
                raise ValueError(f"Pair mismatch for {method}, {seed}, {kind}")
            a, b = clean.correct.to_numpy(bool), noisy.correct.to_numpy(bool)
            same = (clean.pred == noisy.pred).to_numpy()
            transition = np.select([same, a, b], ["same", "correct_to_wrong", "wrong_to_correct"],
                                   default="wrong_to_other_wrong")
            m0, gamma0 = margins(clean)
            mt, gammat = margins(noisy)
            drop = m0 - mt
            acc0, acc = rate(a), rate(b)
            pairs[method, seed] = (acc0, acc, acc0 - acc)
            run = dict(clean_correct=int(a.sum()), noisy_correct=int(b.sum()),
                       A_clean=float(acc0[0]), A_noisy=float(acc[0]), D=float(acc0[0] - acc[0]),
                       CR=float(same.mean()), changed=int((~same).sum()),
                       correct_to_wrong=int((a & ~b).sum()), wrong_to_correct=int((~a & b).sum()),
                       wrong_to_other_wrong=int((~same & ~a & ~b).sum()),
                       margin_down_same_pred=int(((drop > 0) & same).sum()),
                       clean_ties=int((gamma0 == 0).sum()), noisy_ties=int((gammat == 0).sum()))
            section["runs"][f"{method}.{seed}"] = run
            if method == F:
                section["H1a_margin_drop"] = summary(rate(drop))
                if token_change is not None:
                    section["H1b_spearman"] = summary(weighted_spearman(token_change, drop, w))
            if csv_path is not None:
                exports.append(pd.DataFrame(dict(
                    item_id=ids, passage_id=noisy.passage_id.to_numpy(), split=noisy.split.to_numpy(),
                    condition=kind, config_id=method, seed=seed, answer=noisy.answer.to_numpy(),
                    clean_pred=clean.pred.to_numpy(), noisy_pred=noisy.pred.to_numpy(), transition=transition,
                    clean_margin=m0, noisy_margin=mt, margin_drop=drop, clean_gamma=gamma0,
                    noisy_gamma=gammat, tir=token_change, prompt_hash=noisy.prompt_hash.to_numpy())))

        if (F, fp_seed) in pairs:
            for (method, seed), (_, acc, _) in pairs.items():
                section["runs"][f"{method}.{seed}"]["QG"] = float(pairs[F, fp_seed][1][0] - acc[0])
        # No partial-seed averages. Each effect uses the full requested set of matched runs.
        for name, left, right, col in (("H2_D_C_minus_D_F", C, F, 2), ("D_C_minus_D_R", C, R, 2),
                                       ("G_T", S, R, 1), ("B_T", R, S, 2)):
            differences = {}
            for seed in seeds:
                lhs, rhs = pairs.get((left, seed)), pairs.get((right, fp_seed if right == F else seed))
                if lhs is not None and rhs is not None:
                    differences[seed] = lhs[col] - rhs[col]
            if len(differences) == len(seeds):
                section[name] = seed_summary(differences)
                if name == "G_T":
                    gains[kind] = differences

    if len(gains) == len(NOISE_TYPES):
        report["G"] = seed_summary({s: np.mean([gains[k][s] for k in NOISE_TYPES], axis=0)
                                    for s in seeds})
    if exports:
        pd.concat(exports, ignore_index=True).to_csv(csv_path, index=False, lineterminator="\n")
    return report
