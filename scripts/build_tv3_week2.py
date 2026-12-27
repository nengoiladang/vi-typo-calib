"""Assemble a private, weight-free Kaggle input from the verified Week 1 run."""
import argparse
import shutil
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quant.week2 import PARQUET, preflight, read_json
from scripts.reviewed_dev import reviewed_dev
from scripts.tv1_week2 import run as verify_tv1
from vi_typo_calib.data import file_digest, write_json
from vi_typo_calib.review import RAW_FILES, RELEASE_FILES, REVIEW_FILES


def build(week1, dest):
    stage = ROOT / "outputs/week2/tv3" / file_digest(PARQUET)[:16]
    inputs = stage / "week2_inputs"
    manifests = inputs / "selections"
    manifests.mkdir(parents=True, exist_ok=True)
    verify_tv1(week1, stage / "tv1")
    shutil.copyfile(stage / "tv1/handoff.json", inputs / "handoff.json")
    for m in read_json(inputs / "handoff.json")["manifests"]:
        name = f"{m['method']}.seed-{m['seed']}.json"
        shutil.copyfile(week1 / "selections" / name, manifests / name)
    shutil.copyfile(week1 / "gpu_estimate.json", inputs / "gpu_estimate.json")
    # Use the original QA-checked dev predictions, filtered to the current release.
    # Only FP16 goes into this package. Never include trial AWQ predictions.
    frozen = stage / "reviewed"
    if not (frozen / "summary.json").exists():
        reviewed_dev(week1, PARQUET, frozen)
    original = reviewed_dev(week1, PARQUET)
    if original != read_json(frozen / "summary.json"):
        raise ValueError("Stale FP16 source. Rebuild the reviewed directory with scripts/reviewed_dev.py")
    (inputs / "fp16").mkdir(exist_ok=True)
    for f in (frozen / "per_item").glob("fp16__seed-0__*__dev.*"):
        shutil.copyfile(f, inputs / "fp16" / f.name)
    jobs, checks = preflight(inputs)
    write_json(stage / "preflight.json", checks)

    paths = ["requirements-kaggle.txt", "requirements-tv3-kaggle.txt", "configs/tv1_week2.json",
             "quant/config/awq_w4a16.json", "eval/config/eval.yaml", "eval/data/belebele_vie.parquet",
             "eval/data/split_summary.json", "eval/__init__.py", "scripts/tv1_compare_dev.py",
             "data/tv2/version.json", "data/tv2/week2/audit.json", "data/tv2/week2/dev_tir.csv",
             "data/tv2/week2/behavioral_inputs.jsonl"]
    paths += ["data/tv2/" + name for name in RAW_FILES | RELEASE_FILES | REVIEW_FILES]
    for module in ("quant", "vi_typo_calib", "eval/src"):
        paths += [f.relative_to(ROOT).as_posix() for f in (ROOT / module).glob("*.py")]
    files = {name: ROOT / name for name in paths}
    for j in jobs:
        f = Path(j["manifest"])
        files["week2_inputs/selections/" + f.name] = f
    for name in ("gpu_estimate.json", "handoff.json"):
        files["week2_inputs/" + name] = inputs / name
    for f in (inputs / "fp16").glob("fp16__seed-0__*__dev.*"):
        files["week2_inputs/fp16/" + f.name] = f
    checksums = {name: file_digest(path) for name, path in sorted(files.items())}
    write_json(stage / "tv3_week2_input.json", checksums)
    dest.parent.mkdir(exist_ok=True, parents=True)
    tmp = dest.with_suffix(".tmp")
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as z:
        for name, f in sorted(files.items()):
            z.write(f, "tv3-week2/" + name)
        z.write(stage / "tv3_week2_input.json", "tv3-week2/tv3_week2_input.json")
    with ZipFile(tmp) as z:
        if z.testzip():
            raise ValueError("Corrupt archive")
    tmp.replace(dest)
    print(f"{dest}: {len(files)} verified files, {dest.stat().st_size:,} bytes, SHA256 {file_digest(dest)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--week1", type=Path, default=ROOT / "outputs/week1")
    parser.add_argument("--output", type=Path, default=ROOT / "dist/vi-typo-calib-tv3-week2.zip")
    args = parser.parse_args()
    build(args.week1, args.output)
