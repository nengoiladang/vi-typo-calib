"""Verify the TV3 evidence, reproduce paired test analyses and assemble the private TV4 handoff."""
import argparse
from pathlib import Path
import shutil
import sys
from zipfile import ZipFile

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.scripts import build_tv4_week3 as gpu
from eval.src.week3_protocol import settings
from quant.week3 import PLAN_NAME, read, verify_zip
from scripts import build_tv3_test, build_tv3_handoff, tv1_week3, tv2_week3
from scripts.build_tv1_week3 import write_archive
from vi_typo_calib.data import file_digest, write_json

TV3 = ROOT / "data/tv3/week3"
RESULTS = ROOT / "eval/results/week3"
NOTEBOOK = ROOT / "eval/notebooks/tv4_week3_replay.ipynb"
OUTPUT = ROOT / "dist/tv4_week3_handoff.zip"
WORK = gpu.WORK
METHODS = {"fp16": "F", "clean_random": "C", "mixed_random": "R", "mixed_sensitive": "S"}


def check_sources():
    expected = read(TV3 / "results.json")
    base = build_tv3_test.BASE
    original = build_tv3_test.DEST
    test, bench = (base / f"tv3_week3_{name}.zip" for name in ("test", "benchmark"))
    if {p.name: file_digest(p) for p in (original, test, bench)} != expected["sha256"]:
        raise ValueError("Expected the three frozen TV3 archives")
    with ZipFile(original) as bundle, ZipFile(test) as a, ZipFile(bench) as b:
        build_tv3_handoff.check_sources(bundle, a, b)
        out = build_tv3_test.verify(test)
        build_tv3_handoff.check_replay(a, out)
    if read(out / "verification.json") != expected["test"]:
        raise ValueError("Changed TV3 verification counts")
    measured = base / "verified" / file_digest(bench)[:16]
    verify_zip(read(base / "test_input" / PLAN_NAME), bench, measured)
    for table in (out / "inference.csv", out / "behavioral.csv", measured / "benchmark.csv"):
        if table.read_bytes() != (TV3 / table.name).read_bytes():
            raise ValueError(f"Different TV3 table: {table.name}")
    return out


def paired_table(stats, transitions):
    rows = []
    for condition, section in stats["paired"]["by_error"].items():
        for key, metrics in section["runs"].items():
            method, seed = key.split(".")
            n = section["n_pairs"]
            if (sum(metrics[k] for k in ("correct_to_wrong", "wrong_to_correct", "wrong_to_other_wrong"))
                    != metrics["changed"]):
                raise ValueError("Inconsistent transition counts")
            rows.append(dict(condition=condition, model=METHODS[method], config_id=method, seed=int(seed),
                             pairs=n, passages=section["n_passages"], same=n-metrics["changed"], **metrics))
    df = pd.DataFrame(rows)
    names = dict(lost="correct_to_wrong", gained="wrong_to_correct", other_wrong="wrong_to_other_wrong",
                 margin_down_same="margin_down_same_pred")
    keys = ["condition", "config_id", "seed"]
    other = transitions.rename(columns=names).set_index(keys).sort_index()
    pd.testing.assert_frame_equal(df.set_index(keys).sort_index()[other.columns], other)
    return df


def tables(out, *, work=WORK, results_dir=RESULTS):
    stats = read(out / "stats/bootstrap__test.json")
    one = tv1_week3.analyze(out / "per_item", work / "tv1", split="test", allow_test=True)
    two = tv2_week3.analyze(work / "tv2", split="test", allow_test=True, results=out / "per_item", stats=out / "stats")
    if (one["preview"] or any(stats["paired"][k] != v for k, v in one["paired"].items())
            or one["tir_source_sha256"] != stats["paired"]["tir_sha256"]
            or (one["n_runs"], one["n_predictions"], two["runs"], two["predictions"], two["pairs"])
            != (30, 21230, 30, 21230, 14120)):
        raise ValueError("TV1, TV2 and TV4 analyses disagree")
    paired = paired_table(stats, pd.read_csv(work / "tv2/test/transitions.csv"))
    descriptive = pd.DataFrame([r for group in ("per_condition_all", "common_3conditions")
                                for r in stats[group]["descriptive"]])
    descriptive.insert(2, "model", descriptive.method.map(METHODS))
    results = {"accuracy": descriptive.drop(columns=["seeds_present", "per_seed_accuracy"]),
               "by_seed": pd.DataFrame(stats["runs_included"]), "paired_transitions": paired}
    cases = pd.read_csv(work / "tv1/test/rs_pairs.csv")
    results["rs_diagnostics"] = cases.groupby(["condition", "outcome"], as_index=False).agg(
        seed_pairs=("item_id", "size"), unique_items=("item_id", "nunique"),
        mean_F_clean_margin=("F_clean_margin", "mean"), mean_F_margin=("F_margin", "mean"),
        mean_clean_tokens=("clean_tokens", "mean"), mean_tir=("tir", "mean"))
    policy, _ = settings(True)
    spec = read(ROOT / "eval/results/diagnostics/day14_gate.json")["frozen_protocol_spec"]
    refs = read(ROOT / "data/tv2/week2_manifest_refs.json")["runs"]
    results["ct08_dev"] = tv1_week3.compare_ct08(read(tv1_week3.CURRENT / "ct08_all.json"), policy, spec, refs)
    results_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in results.items():
        frame.to_csv(results_dir / f"{name}.csv", index=False, lineterminator="\n")
    for src in (work / "tv1/test/effects.csv", work / "tv1/test/rs_comparison.csv",
                TV3 / "benchmark.csv", TV3 / "behavioral.csv", out / "stats/bootstrap__test.csv"):
        shutil.copyfile(src, results_dir / src.name)
    return stats


def package(out, archive, figures):
    paths = [NOTEBOOK, gpu.INPUT, ROOT / "configs/week3_test.json",
             ROOT / "configs/day14_protocol.json", ROOT / "eval/scripts/tv4_week3.py",
             ROOT / "eval/scripts/build_tv4_week3.py", ROOT / "eval/scripts/tv4_replay.py",
             ROOT / "eval/scripts/reload_tv4.py", ROOT / "scripts/tv1_week3.py", ROOT / "scripts/tv2_week3.py",
             ROOT / "scripts/build_tv3_handoff.py", ROOT / "scripts/build_tv3_test.py",
             ROOT / "scripts/build_tv3_week3.py", ROOT / "scripts/build_tv1_week3.py",
             TV3 / "results.json", TV3 / "inference.csv", TV3 / "costs.json", TV3 / "checkpoints.csv",
             tv1_week3.CURRENT / "tv1_selections.csv", tv1_week3.CURRENT / "tv1_overlap.csv",
             build_tv3_test.BASE / "tv3_week3_benchmark.zip", build_tv3_test.BASE / "tv3_week3_test.zip",
             RESULTS / "summary.json", *figures]
    paths += [ROOT / "eval/src" / f"{n}.py" for n in (
        "paired_metrics", "qa_checks", "stats_bootstrap", "week2_quality", "week3_figures", "week3_protocol",
        "data_belebele", "run_eval", "scoring", "prompt")]
    paths += [RESULTS / f"{n}.csv" for n in (
        "accuracy", "by_seed", "paired_transitions", "rs_diagnostics", "ct08_dev", "effects", "rs_comparison",
        "benchmark", "behavioral", "bootstrap__test")]
    files = {p.relative_to(ROOT).as_posix(): p for p in paths}
    files["test/pairs__test.csv"] = out / "stats/pairs__test.csv"
    files["test/bootstrap__test.json"] = out / "stats/bootstrap__test.json"
    if archive:
        files["test/tv4_week3_replay.zip"] = archive
    write_archive(OUTPUT, files)
    print(f"Private handoff: {OUTPUT}\nSHA-256 {file_digest(OUTPUT)}")


def main(archive=None):
    settings(True)
    out = check_sources()
    stats = tables(out)
    replay = dict(status="pending_gpu", checkpoint="S17", conditions=gpu.COUNTS)
    if archive is None and (WORK / "tv4_week3_replay.zip").exists():
        archive = WORK / "tv4_week3_replay.zip"
    if archive:
        replay = gpu.verify(archive, out / "per_item")
        if archive.resolve() != (WORK / "tv4_week3_replay.zip").resolve():
            shutil.copyfile(archive, WORK / "tv4_week3_replay.zip")
    elif (RESULTS / "summary.json").is_file() and read(RESULTS / "summary.json")["replay"]["status"] == "verified":
        raise FileNotFoundError("Restore the verified TV4 replay ZIP before rebuilding")
    from eval.src.week3_figures import figures
    plots = figures(RESULTS, stats)
    summary = dict(source_sha256=read(TV3 / "results.json")["sha256"], test=read(out / "verification.json"),
                   pairs=14120, bootstrap=stats["bootstrap"], paired=stats["paired"], replay=replay,
                   replay_input_sha256=file_digest(gpu.INPUT), notebook_sha256=file_digest(NOTEBOOK),
                   figures_sha256={p.name: file_digest(p) for p in plots})
    write_json(RESULTS / "summary.json", summary)
    package(out, archive, plots)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow_test", action="store_true", required=True)
    parser.add_argument("--replay", type=Path, help="Kaggle tv4_week3_replay.zip")
    args = parser.parse_args()
    main(args.replay)
