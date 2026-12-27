"""Build the full TV4 input or just the reviewed S17 replay package."""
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
    parser.add_argument("--week2", action="store_true", help="Use the Week 2 notebook's ZIP name")
    parser.add_argument("--reload", action="store_true", help="Only verify and rescore S17 from a saved TV3 Output")
    args = parser.parse_args()
    if args.reload:
        build_reload_bundle()
    else:
        suffix = "-week2" if args.week2 else ""
        build_bundle(ROOT / "dist" / f"vi-typo-calib-tv4{suffix}.zip")
