"""Rebuild private CPU handoffs against the frozen week 3 evidence. No model calls."""
import argparse
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.scripts import build_tv4_week3 as gpu, tv4_week3 as tv4
from eval.src.week3_protocol import settings
from scripts import build_tv1_week3 as tv1, build_tv3_test as tv3, tv2_week3
from vi_typo_calib.data import NOISE_TYPES, file_digest, write_json

WORK = ROOT / "outputs/week3"
DIST = ROOT / "dist"
ONE = ROOT / "data/tv1/week3"
TWO = ROOT / "data/tv2/week3"
CHECKS = ROOT / "eval/qa/week3_checks.json"
RESULTS = tv4.RESULTS
TV2_FILES = ("summary.json", "transitions.csv", "changes.csv", "pairs.csv", "edits.csv")


def check_notes(changes, notes):
    """Every changed F prediction gets one post-test note, including wrong-to-wrong."""
    keys = ["condition", "item_id"]
    if (changes.groupby("condition").size().to_dict() != dict(zip(NOISE_TYPES, (50, 46)))
            or changes.transition.eq("same").any()
            or not notes.source_caveat.isin([0, 1]).all()
            or notes.observation.fillna("").str.strip().eq("").any()
            or notes.observation.duplicated().any()):
        raise ValueError("Unexpected FP16 changes or incomplete semantic notes")
    for frame in (changes, notes):
        if frame[keys].isna().any().any() or frame.duplicated(keys).any():
            raise ValueError("Missing or duplicate condition/item in semantic review")
    a, b = (df.set_index(keys)[["edit", "link"]].sort_index() for df in (changes, notes))
    if not a.equals(b):
        raise ValueError("Review IDs, edit offsets or sources differ from the replay")
    return changes.merge(notes, on=keys + ["edit", "link"], validate="one_to_one")


def conclusions(effects, statements):
    keys = ["hypothesis", "condition", "metric"]
    tested = effects[effects.hypothesis.notna()]
    a, b = (df.set_index(keys, verify_integrity=True).evidence.sort_index()
            for df in (tested, statements))
    if (not a.equals(b) or set(tested.hypothesis) != {"H1a", "H1b", "H2", "H3"}
            or not tested.scope.eq("test").all() or not tested.primary.eq(tested.hypothesis == "H3").all()
            or statements.interpretation.fillna("").str.strip().eq("").any()):
        raise ValueError("Hypotheses differ from the complete test estimates")
    return tested.merge(statements, on=keys + ["evidence"], validate="one_to_one")


def review(one, two):
    cases = pd.read_csv(one / "rs17_disagreements.csv", float_precision="round_trip")
    examples = pd.read_csv(ONE / "rs17_examples.csv")
    keys = ["condition", "item_id"]
    expected = {(kind, side) for kind in NOISE_TYPES for side in ("only_R", "only_S")}
    if (len(cases) != 105 or cases.duplicated(keys).any() or not cases.seed.eq(17).all()
            or len(examples) != 4 or set(zip(examples.condition, examples.outcome)) != expected):
        raise ValueError("Missing R/S comparisons or illustrative cases")
    # Reproducible examples from both directions. The full distribution stays in rs_pairs.csv.
    eligible = cases[cases.clean_state == "both_correct"]
    selected = (eligible.sort_values("F_margin", key=abs, kind="stable")
                .drop_duplicates(["condition", "outcome"]))
    detail = examples.merge(selected, on=keys + ["outcome"], validate="one_to_one")
    if len(detail) != 4 or not (detail.F_margin > detail.F_clean_margin).eq(
            detail.condition == "strip_diacritics").all():
        raise ValueError("Examples do not match the observed F margins")
    stability = pd.read_csv(one / "rs_by_item.csv")
    detail = detail.merge(stability[keys + ["noisy_state_42", "noisy_state_2026"]], on=keys,
                          validate="one_to_one")
    detail.to_csv(one / "examples.csv", index=False, lineterminator="\n")
    findings = conclusions(pd.read_csv(one / "effects.csv", float_precision="round_trip"),
                           pd.read_csv(ONE / "hypotheses.csv"))
    findings.to_csv(one / "hypotheses.csv", index=False, lineterminator="\n")
    notes = check_notes(pd.read_csv(two / "changes.csv", float_precision="round_trip"),
                        pd.read_csv(TWO / "test_observations.csv"))
    notes.to_csv(two / "reviewed_changes.csv", index=False, lineterminator="\n")
    reversals = stability.groupby("condition").winner_reversed.sum().to_dict()
    return dict(rs17_disagreements=len(cases), rs17_examples=len(detail), winner_reversed=reversals,
                fp16_changes=len(notes), unique_questions=notes.item_id.nunique(),
                source_caveats=int(notes.source_caveat.sum()),
                caveat_questions=notes.loc[notes.source_caveat == 1, "item_id"].nunique(),
                post_test_exclusions=0)


def verify_inputs(summary):
    # Build a separate copy even if the original input ZIPs are present.
    stage = WORK / "closure"
    for build, path, sha in (
        (tv3.build, tv3.DEST, summary["source_sha256"][tv3.DEST.name]),
        (gpu.build, gpu.INPUT, summary["replay_input_sha256"]),
    ):
        rebuilt = stage / path.name
        build(rebuilt, stage / path.stem)
        if file_digest(rebuilt) != sha or (path.exists() and file_digest(path) != sha):
            raise ValueError(f"Input differs from Kaggle: {path.name}")
        if not path.exists():
            path.parent.mkdir(exist_ok=True, parents=True)
            rebuilt.replace(path)


def cross_check(summary):
    verify_inputs(summary)
    out = tv4.check_sources()
    stage = WORK / "closure/tables"
    stats = tv4.tables(out, work=WORK, results_dir=stage)
    archive = gpu.WORK / "tv4_week3_replay.zip"
    replay = gpu.verify(archive, out / "per_item")
    saved = tv1.read(tv4.TV3 / "results.json")
    if (replay != summary["replay"] or replay["status"] != "verified"
            or file_digest(tv4.NOTEBOOK) != summary["notebook_sha256"]
            or saved["sha256"] != summary["source_sha256"] or saved["test"] != summary["test"]
            or stats["paired"] != summary["paired"] or stats["bootstrap"] != summary["bootstrap"]
            or stats["paired"]["G"] != saved["G"] or saved["pairs"] != summary["pairs"]):
        raise ValueError("Test, bootstrap or S17 evidence changed")
    tables = sorted(RESULTS.glob("*.csv"))
    if len(tables) != 10 or any(file_digest(stage / p.name) != file_digest(p) for p in tables):
        raise ValueError("Published TV4 tables differ from the CPU replay")
    figures = {p.name: file_digest(p) for p in (RESULTS / "figures").glob("*.png")}
    if figures != summary["figures_sha256"]:
        raise ValueError("Figure checksum mismatch")
    qa = tv1.read(out / "qa_test.json")
    if not qa["ok"] or len(qa["checks"]) != 732 or not all(c["ok"] for c in qa["checks"]):
        raise ValueError("Incomplete test QA")
    return out


def paths(files):
    return {p.relative_to(ROOT).as_posix(): p for p in files}


def cpu_files(out):
    """Extra files needed to replay the team archive in an empty directory."""
    names = set(tv3.FILES + tv3.EXTRA + gpu.SOURCES)
    names.update((
        "scripts/build_tv3_test.py", "scripts/build_tv3_handoff.py", "scripts/build_tv3_week3.py",
        "eval/scripts/build_tv4_week3.py", "eval/scripts/tv4_week3.py", "eval/scripts/reload_tv4.py",
        "eval/src/week2_quality.py", "eval/src/tv2_integrity.py", "eval/src/week3_figures.py",
        "quant/manifest_adapter.py", "eval/results/stats/bootstrap__dev.json",
        "eval/results/stats/pairs__dev.csv", "eval/results/stats/bootstrap__dev.csv",
        "eval/results/current/progress_manifest.json", "eval/results/current/preflight.json",
        "eval/results/current/rs_dev.json", "eval/results/reload_check/checkpoint_audit.json",
        "eval/results/reload_check/import.json", "eval/qa/label_check_20.csv", "eval/qa/cross_check_log.md",
        "notebooks/tv3_week3_test_kaggle.ipynb", "tests/test_week3_closure.py", "PLAN.md", "README.md",
    ))
    files = [ROOT / name for name in names]
    for row in tv1.read(tv1.CURRENT / "progress_manifest.json")["runs"]:
        files.append(tv1.CURRENT / Path(row["checkpoint"]).parent / "run_meta.json")
    for run in tv1.read(ROOT / "eval/results/stats/bootstrap__dev.json")["runs_included"]:
        key = "{config_id}__seed-{seed}__{condition}__dev".format(**run)
        files.extend(tv1.CURRENT / "per_item" / (key + ext) for ext in (".jsonl", ".meta.json", ".csv"))
    files.extend(tv4.TV3 / name for name in ("benchmark.csv", "behavioral.csv", "inference.csv",
                 "costs.json", "checkpoints.csv", "demo_dev.csv", "selection_summary.json"))
    files.extend(RESULTS / "figures" / name for name in tv1.read(RESULTS / "summary.json")["figures_sha256"])
    files.extend([tv3.DEST, gpu.INPUT, tv3.TOKENIZER, gpu.WORK / "tv4_week3_replay.zip",
                  tv3.BASE / "tv3_week3_test.zip", tv3.BASE / "tv3_week3_benchmark.zip",
                  out / "stats/pairs__test.csv", out / "stats/bootstrap__test.json", tv4.NOTEBOOK])
    return paths(files)


def package(dev, out):
    one, two = WORK / "tv1/test", WORK / "tv2/test"
    evidence = review(one, two)
    summary = tv1.read(RESULTS / "summary.json")
    runs = summary["replay"]["verification"]["runs"]
    checks = dict(protocol=tv1.read(one / "summary.json")["protocol"], test=summary["test"],
                  paired_rows=summary["pairs"], review=evidence, bootstrap=summary["bootstrap"],
                  replay=dict(checkpoint="S17", status=summary["replay"]["status"],
                              predictions=sum(r["n_reloaded_items"] for r in runs),
                              scores=sum(r["n_logp_compared"] for r in runs),
                              changed=sum(r["pred_changed"] for r in runs),
                              max_error=max(r["max_abs_dlogp"] for r in runs)),
                  sources=summary["source_sha256"] | {gpu.INPUT.name: summary["replay_input_sha256"],
                      "tv4_week3_replay.zip": summary["replay"]["archive_sha256"]})
    tracked = [ONE / "hypotheses.csv", ONE / "rs17_examples.csv", TWO / "test_observations.csv",
               TWO / "test_summary.json", tv4.TV3 / "results.json", RESULTS / "summary.json",
               *sorted(RESULTS.glob("*.csv"))]
    private = [one / name for name in (*tv1.ANALYSIS_FILES, "examples.csv", "hypotheses.csv")]
    reviewed = [two / name for name in (*TV2_FILES, "reviewed_changes.csv")]
    checks["sha256"] = {k: file_digest(p) for k, p in paths(tracked + private + reviewed).items()}
    write_json(CHECKS, checks)

    shared = paths([CHECKS, *tracked, ROOT / "configs/week3_test.json", ROOT / "configs/day14_protocol.json",
                    ROOT / "scripts/close_week3.py", ROOT / "eval/qa/day14_team_decision.md",
                    ROOT / "eval/src/week3_protocol.py", ROOT / "scripts/tv1_week3.py",
                    ROOT / "scripts/tv2_week3.py", ROOT / "scripts/tv2_week2.py"])
    first = dev | shared | paths(private + [ROOT / "data/tv1/behavioral.jsonl"])
    # Include only the tokenization and dry-run evidence needed for calibration replay.
    w1 = ROOT / "outputs/week1"
    first.update(paths([w1 / "quant_trial/checkpoint/tokenizer.json", w1 / "quant_trial/run_meta.json",
                        *(w1 / "manifest_dry_run" / r / "run_meta.json"
                          for r in tv1.read(tv1.TV2 / "week2_manifest_refs.json")["runs"])]))
    data = [tv1.TV2 / name for name in tv1.read(tv1.TV2 / "version.json")["sha256"]]
    data += [tv1.TV2 / "version.json", tv1.TV2 / "week2_manifest_refs.json",
             tv1.TV2 / "week2/audit.json", tv1.TV2 / "week2/dev_tir.csv",
             tv1.TV2 / "week2/behavioral_inputs.jsonl", ROOT / "docs/tv2_week3.md",
             *(ROOT / f"data/tv{m}/behavioral.jsonl" for m in (1, 2, 3, 4)),
             *(TWO / n for n in ("summary.json", "transitions.csv", "changes.csv", "observations.csv"))]
    second = shared | paths(data + reviewed + [WORK / "tv2/dev" / n for n in TV2_FILES])
    for name, files in (("tv1_week3_handoff", first), ("tv2_week3_handoff", second),
                        ("week3_handoff", first | second | cpu_files(out))):
        dest = DIST / (name + ".zip")
        tv1.write_archive(dest, files)
        print(f"{dest.name}: {len(files)} files, SHA-256 {file_digest(dest)}")


def main(allow_test):
    settings(allow_test)
    summary = tv1.read(RESULTS / "summary.json")
    out = cross_check(summary)
    dev = tv1.build(DIST / "tv1_week3_dev.zip")
    tv2_week3.analyze(WORK / "tv2")
    for source, published in [(WORK / "tv2/dev" / n, TWO / n) for n in TV2_FILES[:3]] + [
            (WORK / "tv2/test/summary.json", TWO / "test_summary.json")]:
        if file_digest(source) != file_digest(published):
            raise ValueError(f"Changed TV2 data: {published.name}")
    package(dev, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow_test", action="store_true", required=True)
    main(parser.parse_args().allow_test)
