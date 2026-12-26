"""Descriptive analysis of calibration inputs. No evaluation predictions."""

from itertools import combinations, groupby
from statistics import correlation, fmean, median

from .data import NOISE_TYPES, VARIANTS
from .selection import METHODS


def _midranks(values):
    ranks = [0.0] * len(values)
    ordered = sorted(range(len(values)), key=values.__getitem__)
    start = 0
    for _, group in groupby(ordered, key=values.__getitem__):
        indices = list(group)
        end = start + len(indices)
        for i in indices:
            ranks[i] = (start + 1 + end) / 2
        start = end
    return ranks


def spearman(x, y):
    if len(x) != len(y):
        raise ValueError("Spearman requires paired observations")
    if len(set(x)) < 2 or len(set(y)) < 2:
        return None
    return correlation(_midranks(x), _midranks(y))


def _distribution(rows, *fields):
    result = {}
    for field in fields:
        values = [r[field] for r in rows]
        for stat in (min, median, fmean, max):
            name = "mean" if stat is fmean else stat.__name__
            result[f"{field}_{name}"] = stat(values)
    return result


def analyze_pool(scores, candidates, top_audit):
    """The Week 2 corpus has a single stratum. Rank each noise independently."""
    details, summaries = {}, []
    for kind in NOISE_TYPES:
        ranked = sorted(scores, key=lambda r: (-r["sensitivity"][kind], r["id"]))
        high = ranked[:(len(ranked) + 3) // 4]
        if [r["id"] for r in high] != top_audit[kind]["top_ids"]:
            raise ValueError(f"Incorrect top quartile for {kind}")
        rows = []
        for rank, score in enumerate(ranked, start=1):
            key = score["id"]
            edits = candidates[key]["noise_metadata"][kind]
            lengths = score["prefix_lengths"]
            delta = lengths[kind] - lengths["clean"]
            row = {"id": key, "variant": kind, "rank_by_score_then_id": rank,
                   "in_top": rank <= len(high), "sensitivity": score["sensitivity"][kind],
                   "clean_prefix": lengths["clean"], "prefix": lengths[kind],
                   "tir": delta / lengths["clean"], "edits": edits["changed"],
                   "eligible": edits["eligible"], "density": edits["actual"]}
            details[key, kind] = row
            rows.append(row)
        for group, subset in (("all", rows), ("top25", rows[:len(high)])):
            tir = [r["tir"] for r in subset]
            sensitivity = [r["sensitivity"] for r in subset]
            summaries.append({
                "variant": kind, "group": group, "n": len(subset),
                "positive_scores": sum(s > 0 for s in sensitivity),
                "tir_negative": sum(t < 0 for t in tir), "tir_zero": tir.count(0),
                "tir_positive": sum(t > 0 for t in tir),
                "spearman": spearman(tir, sensitivity) if group == "all" else None,
                **_distribution(subset, "sensitivity", "tir", "prefix", "edits", "density"),
            })
    return details, summaries


def analyze_selections(manifests, details):
    groups, ids = [], {}
    for m in manifests:
        method, seed = m["method"], m["seed"]
        for kind in VARIANTS:
            entries = [e for e in m["entries"] if e["variant"] == kind]
            if not entries:
                continue
            ids[method, seed, kind] = {e["id"] for e in entries}
            cuts = [e["original_tokens"] - e["useful_tokens"] for e in entries]
            group = {"method": method, "seed": seed, "variant": kind, "n": len(entries),
                     "tokens": sum(e["useful_tokens"] for e in entries),
                     "trimmed_sequences": sum(c > 0 for c in cuts), "tokens_removed": sum(cuts),
                     **_distribution(entries, "prefix_tokens", "original_tokens", "useful_tokens",
                                     "continuation_tokens_kept")}
            if kind != "clean":
                rows = [details[e["id"], kind] for e in entries]
                group["in_top"] = sum(r["in_top"] for r in rows)
                if method == "mixed_sensitive" and group["in_top"] != len(entries):
                    raise ValueError(f"S{seed} contains a {kind} sample outside the top quartile")
                group.update(_distribution(rows, "sensitivity", "tir", "edits", "density"))
            groups.append(group)

    # An article can occur under different conditions. Compare like variants only.
    overlaps = []
    for (m1, b1, kind), (m2, b2, other) in combinations(ids, 2):
        if kind != other or not (m1 == m2 or (b1 == b2 and {m1, m2} == set(METHODS[1:]))):
            continue
        a, b = ids[m1, b1, kind], ids[m2, b2, kind]
        overlaps.append({"variant": kind, "method_a": m1, "seed_a": b1, "n_a": len(a),
                         "method_b": m2, "seed_b": b2, "n_b": len(b),
                         "shared": len(a & b), "union": len(a | b),
                         "jaccard": len(a & b) / len(a | b)})
    return groups, overlaps
