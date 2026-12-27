"""Reproduce the TV1 Week 2 handoff on CPU, without inference or changes to the release."""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quant.manifest_adapter import load_and_validate_manifest, load_quant_config, summarize_records
from vi_typo_calib.data import (NOISE_TYPES, VARIANTS, digest, file_digest, load_config,
                                prepare_candidate, read_jsonl, validate_candidates, write_json)
from vi_typo_calib.noise import variants
from vi_typo_calib.review import compare_reviews
from vi_typo_calib.scoring import load_score_run
from vi_typo_calib.selection import build_manifests
from vi_typo_calib.selection_analysis import analyze_pool, analyze_selections

TV2 = ROOT / "data/tv2"
PLAN = ROOT / "configs/tv1_week2.json"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_table(path, rows):
    columns = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def check_behavioral(groups, seed):
    if len(groups) != 5 or len({g["group_id"] for g in groups}) != 5:
        raise ValueError("Expected five distinct TV1 groups")
    counts = Counter()
    for g in groups:
        key = g["group_id"]
        expected, _ = variants(g["clean"], key, seed)
        if expected != {k: g[k] for k in NOISE_TYPES}:
            raise ValueError(f"{key}: noise mismatch")
        if (set(g["choices"]) != set("ABCD") or len(set(g["choices"].values())) != 4
                or len({g[k] for k in (*VARIANTS, "directional")}) != 4
                or g["answer"] == g["directional_answer"]
                or any(g[k] not in g["choices"] for k in ("answer", "directional_answer"))):
            raise ValueError(f"{key}: invalid choices, questions or labels")
        counts.update([g["answer"]] * 3 + [g["directional_answer"]])
    return dict(sorted(counts.items()))


def verify_scores(root, plan):
    from vi_typo_calib.week1 import Qwen

    cfg = load_config(ROOT / "configs/tv1_week1.json")
    meta, scores = load_score_run(root / "scoring/full")
    identity = {k: v for k, v in meta.items() if k not in {
        "run_id", "status", "sessions", "synthetic_run", "scored_candidates", "scores_sha256"}}
    if (meta["synthetic_run"] or meta["config"] != cfg
            or digest(identity) != meta["run_id"] or meta["run_id"] != plan["score_run_id"]
            or meta["scores_sha256"] != plan["scores_sha256"]):
        raise ValueError("Expected the original full FP16 scoring run")
    for key, name in (("input_sha256", "candidates.jsonl"), ("exclusion_sha256", "exclude_documents.json")):
        if file_digest(TV2 / name) != meta[key]:
            raise ValueError(f"Scoring input changed: {name}")
    raw = read_jsonl(TV2 / "candidates.jsonl")
    validate_candidates(raw, set(read_json(TV2 / "exclude_documents.json")))
    candidates = {row["id"]: row for row in raw}
    if len(raw) != plan["candidates"] or sorted(candidates) != meta["candidate_ids"]:
        raise ValueError("Scored IDs differ from the full calibration pool")

    # Use only the saved tokenizer for an independent encoding check. No trial weights or samples.
    tokenizer_file = root / "quant_trial/checkpoint/tokenizer.json"
    saved = read_json(root / "quant_trial/run_meta.json")
    if (saved["model_revision"] != cfg["model_revision"]
            or file_digest(tokenizer_file) != saved["checkpoint_files_sha256"]["tokenizer.json"]):
        raise ValueError("Saved tokenizer revision or checksum mismatch")
    tokenizer = Qwen(tokenizer_file)
    for score in scores:
        row = candidates[score["id"]]
        noise = variants(row["clean_prefix"], row["id"], plan["noise_seed"])
        if (row["synthetic"] or row["stratum"] != plan["stratum"]
                or digest(noise) != digest([row["noisy_prefixes"], row["noise_metadata"]])):
            raise ValueError(f"Unexpected source or noise for {row['id']}")
        prepared = prepare_candidate(row, tokenizer, cfg)
        if any(score[k] != v for k, v in prepared.items()):
            raise ValueError(f"Saved tokens or provenance differ for {row['id']}")
    return meta, scores, candidates


def verify_manifests(root, meta, scores, plan):
    cfg = meta["config"]
    awq = load_quant_config()
    if digest(awq) != plan["awq_config_digest"]:
        raise ValueError("AWQ config changed since the Week 1 dry runs")
    expected = build_manifests(scores, meta, token_budget=cfg["token_budget"],
                               seeds=cfg["seeds"], top_fraction=cfg["top_fraction"])
    manifests, checks = [], []
    for exp in expected:
        name = f"{exp['method']}.seed-{exp['seed']}"
        path = root / "selections" / f"{name}.json"
        manifest, records = load_and_validate_manifest(path, awq)
        if manifest != exp:
            raise ValueError(f"{name}: selection differs from deterministic replay")
        for entry, rec in zip(exp["entries"], records, strict=True):
            if (entry["id"] != rec["id"] or entry["variant"] != rec["variant"]
                    or entry["token_ids"] != rec["input_ids"]
                    or rec["attention_mask"] != [1] * entry["useful_tokens"]):
                raise ValueError(f"{name}: AWQ adapter changed the input")
        audit = summarize_records(manifest, records)
        dry = read_json(root / "manifest_dry_run" / name / "run_meta.json")
        if (dry["status"] != "dry_run" or dry["audit"] != audit
                or dry["manifest_sha256"] != manifest["manifest_sha256"]
                or any(dry[k] != awq[k] for k in ("model_id", "model_revision", "quantization",
                                                  "dtype", "attn_implementation", "max_sequence_tokens"))):
            raise ValueError(f"{name}: mismatch with TV3 dry run")
        manifests.append(manifest)
        checks.append({**audit, "file_sha256": file_digest(path),
                       "unique_ids": len({e["id"] for e in manifest["entries"]})})
    for seed in cfg["seeds"]:
        clean = [[e for e in m["entries"] if e["variant"] == "clean"]
                 for m in manifests if m["seed"] == seed and m["method"].startswith("mixed_")]
        if len(clean) != 2 or clean[0] != clean[1]:
            raise ValueError(f"Seed {seed}: R and S clean entries differ")
    return manifests, checks


def bundle_handoff(destination, root, output, checks):
    """Only calibration artifacts and the five new groups. Exclude reviews and checkpoint weights."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(destination, "w", compression=ZIP_DEFLATED) as archive:
        for check in checks:
            path = f"selections/{check['method']}.seed-{check['seed']}.json"
            archive.write(root / path, path)
        for name in ("run.json", "scores.jsonl"):
            archive.write(root / "scoring/full" / name, f"scoring/full/{name}")
        for name in ("candidates.csv", "pool.csv", "selections.csv", "overlap.csv", "handoff.json"):
            archive.write(output / name, f"reports/{name}")
        for name in ("data/tv1/behavioral.jsonl", "docs/tv1_week2.md", "configs/tv1_week1.json",
                     "configs/tv1_week2.json", "quant/config/awq_w4a16.json"):
            archive.write(ROOT / name, name)
    with ZipFile(destination) as archive:
        if archive.testzip():
            raise ValueError("Corrupt TV1 handoff archive")


def run(root, output, bundle=None):
    plan = read_json(PLAN)
    calibration = plan["calibration"]
    meta, scores, candidates = verify_scores(root, calibration)
    manifests, checks = verify_manifests(root, meta, scores, calibration)
    top = manifests[0]["top_pool_audit"][calibration["stratum"]]
    details, pools = analyze_pool(scores, candidates, top)
    groups, overlaps = analyze_selections(manifests, details)
    behavioral = read_jsonl(ROOT / "data/tv1/behavioral.jsonl")
    if digest(behavioral) != plan["behavioral_groups_digest"]:
        raise ValueError("TV1 behavioral groups changed since protocol version")
    report = {"protocol": plan["protocol_version"], "protocol_digest": digest(plan),
              "score_run_id": meta["run_id"], "scores_sha256": meta["scores_sha256"],
              "candidates": len(scores), "retokenized_sequences": len(scores) * len(VARIANTS),
              "behavioral_labels": check_behavioral(behavioral, calibration["noise_seed"]),
              "manifests": checks}
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in (("candidates", details.values()), ("pool", pools),
                       ("selections", groups), ("overlap", overlaps)):
        write_table(output / f"{name}.csv", rows)
    write_json(output / "handoff.json", report)
    if bundle is not None:
        bundle_handoff(bundle, root, output, checks)
    print(f"Verified {len(scores)} candidates, {len(checks)} manifests. Reports in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=ROOT / "outputs/week1")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/week2/tv1")
    parser.add_argument("--reviews-only", action="store_true", help="Compare reviews without Kaggle files")
    parser.add_argument("--bundle", type=Path, help="Also package the verified TV1 handoff as a ZIP")
    args = parser.parse_args()
    if args.reviews_only and args.bundle:
        parser.error("--bundle requires the full audit")
    if not args.reviews_only:
        run(args.run_root, args.output, args.bundle)
    review = compare_reviews(TV2)
    write_json(args.output / "review.json", review)
    print("Completed reviews:", review["completed_by_member"], "Agreement:", review["agreement"])
