"""Build the TV1 dev handoff from the repository and the extracted week 1 run.

Run python scripts/build_tv1_week3.py. The ZIP supplements the project checkout.
Only explicitly listed calibration files and dev results are included.
"""

import argparse
import hashlib
import math
import sys
from pathlib import Path
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import tv1_week2, tv1_week3
from scripts.tv1_week3 import CURRENT, TV2, read
from vi_typo_calib.data import file_digest, write_json
from vi_typo_calib.scoring import load_score_run, write_score_csv


ANALYSIS_FILES = (
    "summary.json", "effects.csv", "rs_comparison.csv", "rs_pairs.csv",
    "rs17_disagreements.csv", "rs_by_item.csv", "rs_transitions.csv",
)
DEV_FILES = ANALYSIS_FILES + ("calibration_dev.csv", "ct08_dev.csv")
SOURCE_FILES = (
    "configs/day14_protocol.json", "configs/tv1_week1.json", "configs/tv1_week2.json",
    "data/tv1/references.bib", "data/tv2/week2_manifest_refs.json", "quant/config/awq_w4a16.json",
    "eval/results/current/ct08_all.json", "eval/results/current/tv1_score_run.json",
    "eval/results/current/tv1_selections.csv", "eval/results/current/tv1_overlap.csv",
    "eval/src/paired_metrics.py", "eval/src/stats_bootstrap.py",
    "scripts/tv1_week2.py", "scripts/tv1_compare_dev.py", "scripts/tv1_week3.py",
    "scripts/build_tv1_week3.py", "tests/test_day14_protocol.py", "tests/test_tv1_week3.py",
    "vi_typo_calib/data.py", "vi_typo_calib/scoring.py", "vi_typo_calib/selection.py",
    "vi_typo_calib/selection_analysis.py",
)


def calibration_files(run_root, output):
    """Replay tokenization and selection, checking the exact inputs used by TV3."""
    tv1_week2.run(run_root, output)
    handoff = read(output / "handoff.json")
    refs = read(TV2 / "week2_manifest_refs.json")["runs"]
    selection = read(run_root / "selections/selection_summary.json")
    meta, rows = load_score_run(run_root / "scoring/full")
    if (meta != read(CURRENT / "tv1_score_run.json") or selection["score_run_id"] != meta["run_id"]
            or selection["synthetic_run"] is not False or selection["seeds"] != meta["config"]["seeds"]
            or selection["token_budget"] != meta["config"]["token_budget"]
            or selection["manifest_count"] != len(refs) or len(refs) != len(handoff["manifests"])
            or not 0 < selection["selection_seconds"] < math.inf):
        raise ValueError("Unexpected scoring or selection metadata")
    for name in ("selections.csv", "overlap.csv"):
        if file_digest(output / name) != file_digest(CURRENT / ("tv1_" + name)):
            raise ValueError(f"Calibration replay differs from saved {name}")
    write_score_csv(output / "scores.csv", rows)
    if file_digest(output / "scores.csv") != file_digest(run_root / "scoring/full/scores.csv"):
        raise ValueError("Scores CSV does not match the verified FP16 rows")
    files = {f"outputs/week1/{p}": run_root / p for p in
             ("scoring/full/run.json", "scoring/full/scores.jsonl", "scoring/full/scores.csv",
              "selections/selection_summary.json")}
    for entry in handoff["manifests"]:
        name = f"{entry['method']}.seed-{entry['seed']}"
        if entry["manifest_sha256"] != refs[name]["manifest_sha256"]:
            raise ValueError(f"TV3 manifest mismatch for {name}")
        files[f"outputs/week1/selections/{name}.json"] = run_root / f"selections/{name}.json"
    ct08 = read(CURRENT / "ct08_all.json")
    # All stages are shared. Do not charge the full scoring cost to each checkpoint.
    write_json(output / "costs.json", dict(
        score_run_id=meta["run_id"], candidates=len(rows), manifests=len(refs),
        scoring_seconds=sum(s["scoring_seconds"] for s in meta["sessions"]),
        scoring_gpu=meta["model"]["device_name"], selection_seconds=selection["selection_seconds"],
        ct08_dev_seconds=ct08["total_seconds"], ct08_gpu=ct08["gpu"]))
    for name in ("handoff.json", "costs.json", "candidates.csv", "pool.csv"):
        files[f"outputs/week3/tv1/calibration/{name}"] = output / name
    return files


# The accepted Kaggle inputs used a mixed Windows checkout. Only these source
# files were CRLF. Reproduce their bytes before hashing, never normalize logs,
# model data, prediction rows, frozen releases, or a received SHA256SUMS.
KAGGLE_CRLF = frozenset({
    "eval/__init__.py", "eval/config/eval.yaml", "eval/src/__init__.py",
    "eval/src/bench.py", "eval/src/data_belebele.py", "eval/src/prompt.py",
    "eval/src/qa_checks.py", "eval/src/run_eval.py", "eval/src/scoring.py",
    "eval/src/stats_bootstrap.py", "quant/__init__.py", "quant/checkpoint.py",
    "quant/config/awq_w4a16.json", "requirements-kaggle.txt", "requirements-tv3-kaggle.txt",
    "vi_typo_calib/data.py", "vi_typo_calib/noise.py", "vi_typo_calib/review.py",
    "vi_typo_calib/week1.py",
})


def archive_bytes(name, path, *, kaggle_input=False):
    data = path.read_bytes()
    if (name.endswith((".py", ".ipynb", ".md", ".bib"))
            or name == "eval/qa/label_check_20.csv"
            or name in ("requirements-kaggle.txt", "requirements-tv3-kaggle.txt", "pyproject.toml")
            or name.startswith(("configs/", "quant/config/", "eval/config/"))
            or name in ("data/tv1/behavioral.jsonl", "data/tv3/behavioral.jsonl", "data/tv4/behavioral.jsonl")):
        data = data.replace(b"\r\n", b"\n")
        if kaggle_input and name in KAGGLE_CRLF:
            data = data.replace(b"\n", b"\r\n")
    return data


def write_archive(destination, files, *, kaggle_input=False):
    """Reproducible entries and per-file digests. Publish only after reading the ZIP back."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_name(f"{destination.name}.{uuid4().hex}.tmp")
    try:
        sums = []
        with ZipFile(temp, "w") as z:
            for name, path in sorted(files.items()):
                data = archive_bytes(name, path, kaggle_input=kaggle_input)
                sums.append(f"{hashlib.sha256(data).hexdigest()}  {name}\n")
                z.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)
            z.writestr(ZipInfo("SHA256SUMS"), "".join(sums))
        with ZipFile(temp) as z:
            if z.testzip() or z.read("SHA256SUMS").decode() != "".join(sums):
                raise ValueError("Archive verification failed")
        temp.replace(destination)
    finally:
        temp.unlink(missing_ok=True)


def build(destination, run_root=ROOT / "outputs/week1", output=ROOT / "outputs/week3/tv1"):
    if destination.suffix.lower() != ".zip":
        raise ValueError("Expected a ZIP destination")
    dev = tv1_week3.analyze(CURRENT / "per_item", output, split="dev")
    reference = read(ROOT / "eval/results/stats/bootstrap__dev.json")["paired"]
    if (dev["split"] != "dev" or dev["preview"] or dev["tir_source_sha256"] != reference["tir_sha256"]
            or any(value != reference[key] for key, value in dev["paired"].items())
            or read(output / "dev/summary.json")["rs"] != read(CURRENT / "rs_dev.json")["by_seed"]):
        raise ValueError("TV1 dev results differ from the frozen TV4 statistics")
    files = {name: ROOT / name for name in SOURCE_FILES}
    files.update(calibration_files(run_root, output / "calibration"))
    files.update({f"outputs/week3/tv1/dev/{name}": output / "dev" / name for name in DEV_FILES})
    write_archive(destination, files)
    print(f"Verified {len(files)} files in {destination} (SHA-256 {file_digest(destination)})")
    return files


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=ROOT / "outputs/week1")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/week3/tv1")
    parser.add_argument("--bundle", type=Path, default=ROOT / "dist/tv1_week3_dev.zip")
    args = parser.parse_args()
    build(args.bundle, args.run_root, args.output)
