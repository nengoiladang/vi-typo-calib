"""Build a TV4 input bundle without model weights or test predictions."""
import argparse
import json
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.build_week1_bundle import build_bundle
from vi_typo_calib.data import file_digest


def build_week3_bundle(destination=None):
    from eval.src.prompt import load_config
    from eval.src.week3 import preflight
    preflight(load_config())
    patterns = (
        "requirements-kaggle.txt", "requirements-tv3-kaggle.txt", "configs/day14_protocol.json",
        "configs/tv1_week2.json", "vi_typo_calib/*.py", "scripts/tv1_compare_dev.py", "scripts/tv1_week3.py",
        "quant/__init__.py", "quant/checkpoint.py", "quant/config/awq_w4a16.json",
        "eval/__init__.py", "eval/src/*.py", "eval/scripts/reload_tv4.py", "eval/scripts/tv4_week3.py",
        "eval/config/eval.yaml", "eval/data/belebele_vie.parquet", "eval/data/split_summary.json",
        "eval/qa/day14_team_decision.md", "eval/results/diagnostics/day14_gate.json",
        "eval/results/current/progress_manifest.json", "eval/results/current/tv1_score_run.json",
        "eval/results/current/quant/**/run_meta.json", "eval/results/current/per_item/*__dev.*",
        "eval/results/stats/pairs__dev.csv", "eval/results/stats/bootstrap__dev.json",
        "data/tv2/*.json", "data/tv2/*.jsonl", "data/tv2/*.csv", "data/tv2/week3/transitions.csv",
        "data/tv2/week2/behavioral_inputs.jsonl", "data/tv2/week2/dev_tir.csv", "data/tv2/week2/audit.json",
    )
    paths = sorted({p for pattern in patterns for p in ROOT.glob(pattern) if p.is_file()})
    checksums = {p.relative_to(ROOT).as_posix(): file_digest(p) for p in paths}
    dest = Path(destination or ROOT / "dist/vi-typo-calib-tv4-week3.zip")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(dest, "w", compression=ZIP_DEFLATED) as z:
        z.writestr("tv4-week3/input_manifest.json", json.dumps(checksums, indent=2))
        for p, name in zip(paths, checksums, strict=True):
            z.write(p, "tv4-week3/" + name)
    print(dest, file_digest(dest))
    return dest


def build_reload_bundle():
    from eval.scripts.reload_tv4 import check_reference
    check_reference()
    patterns = (
        "requirements-kaggle.txt", "requirements-tv3-kaggle.txt", "vi_typo_calib/*.py", "quant/__init__.py",
        "quant/checkpoint.py", "eval/src/*.py", "eval/scripts/reload_tv4.py", "eval/config/eval.yaml",
        "data/tv2/*.*", "eval/data/belebele_vie.parquet", "eval/data/split_summary.json",
        "eval/qa/label_check_20.csv", "eval/qa/label_adjudication.md", "eval/results/current/progress_manifest.json",
        "eval/results/current/quant/**/run_meta.json", "eval/results/current/per_item/*__dev.*",
    )
    files = sorted({p for pattern in patterns for p in ROOT.glob(pattern) if p.is_file()})
    dest = ROOT / "dist/vi-typo-calib-tv4-reload.zip"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(dest, "w", compression=ZIP_DEFLATED) as z:
        checksums = {p.relative_to(ROOT).as_posix(): file_digest(p) for p in files}
        z.writestr("tv4-reload/tv4_reload_manifest.json", json.dumps(checksums, indent=2))
        for p, name in zip(files, checksums, strict=True):
            z.write(p, "tv4-reload/" + name)
    print(dest, file_digest(dest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--week2", action="store_true", help="Use the Week 2 notebook's ZIP name")
    group.add_argument("--week3", action="store_true", help="Package the current day-14 protocol and DEV evidence")
    group.add_argument("--reload", action="store_true", help="Only verify and rescore S17 from a saved TV3 Output")
    args = parser.parse_args()
    if args.week3:
        build_week3_bundle()
    elif args.reload:
        build_reload_bundle()
    else:
        suffix = "-week2" if args.week2 else ""
        build_bundle(ROOT / "dist" / f"vi-typo-calib-tv4{suffix}.zip")
