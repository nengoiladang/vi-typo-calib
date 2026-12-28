"""Recheck the combined Kaggle run and package its evidence for the team on CPU."""
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.scripts.reload_tv4 import verify_execution
from quant import week3, week3_eval
from scripts.build_tv1_week3 import write_archive
from scripts.build_tv3_test import BASE, DEST as INPUT, verify
from scripts.build_tv3_week3 import DATA
from vi_typo_calib.data import VARIANTS, digest, file_digest, read_jsonl, write_json

DEST = ROOT / "dist/tv3_week3_handoff.zip"
TABLES = ("inference.csv", "behavioral.csv", "stats/bootstrap__test.csv",
          "stats/bootstrap__test.json", "stats/pairs__test.csv")


def check_sources(bundle, test, bench):
    """The two exports for this handoff must come from the same combined input."""
    for z in (bundle, test, bench):
        names = z.namelist()
        if (len(names) != len(set(names)) or sum(i.file_size for i in z.infolist()) > 100_000_000
                or z.testzip()):
            raise ValueError("Duplicate, oversized or corrupt ZIP")
    sums = bundle.read("SHA256SUMS")
    if test.read("input_checksums.txt") != sums or bench.read("SHA256SUMS") != sums:
        raise ValueError("Input manifests differ")
    expected = {name: checksum for checksum, name in
                (line.split("  ", 1) for line in sums.decode().splitlines())}
    actual = {n: hashlib.sha256(bundle.read(n)).hexdigest() for n in bundle.namelist() if n != "SHA256SUMS"}
    if expected != actual:
        raise ValueError("Input bundle differs from the recorded checksums")
    for name in ("checkpoints.csv", "demo_dev.csv", "costs.json", week3.PLAN_NAME):
        if bench.read(name) != bundle.read(name):
            raise ValueError(f"Benchmark input changed: {name}")
        if name != week3.PLAN_NAME and file_digest(DATA / name) != expected[name]:
            raise ValueError(f"Local evidence changed: {name}")


def check_replay(test, out):
    for name in TABLES:
        if test.read(name) != (out / name).read_bytes():
            raise ValueError(f"Kaggle and CPU disagree: {name}")
    local = week3.read(out / "qa_test.json")
    remote = json.loads(test.read("qa_test.json"))
    # Only the result directory in the discovery check depends on the machine.
    for report in (local, remote):
        for item in report["checks"]:
            if item["check"] == "có ít nhất một lượt kết quả":
                prefix, _, folder = item["detail"].rpartition(" trong ")
                item["detail"] = [prefix, Path(folder).name]
    if local != remote:
        raise ValueError("QA report differs from local verification")
    for code in week3_eval.codes("S2026"):
        for condition in VARIANTS:
            rows, _, meta = week3_eval.files_for(code, condition)
            m = week3.read(out / meta)
            verify_execution(m)
            if digest([r["item_id"] for r in read_jsonl(out / rows)]) != m["item_ids_sha256"]:
                raise ValueError(f"Item order changed: {rows}")


def inference_costs(rows):
    recorded = 0
    resumed = {}
    seconds = 0.0
    for row in rows:
        count, reused = int(row["n_items"]), int(row["resumed_rows"])
        if not 0 <= reused <= count:
            raise ValueError("Invalid number of resumed predictions")
        if reused:
            resumed[row["code"] + "." + row["condition"]] = reused
        recorded += count - reused
        seconds += float(row["elapsed_seconds"])
    return dict(timed_predictions=recorded, resumed_predictions_by_run=resumed,
                timing_complete=not resumed, recorded_scoring_seconds=round(seconds, 3))


def build():
    test = BASE / "tv3_week3_test.zip"
    bench = BASE / "tv3_week3_benchmark.zip"
    with ZipFile(INPUT) as source, ZipFile(test) as a, ZipFile(bench) as b:
        check_sources(source, a, b)
        if json.loads(a.read("progress.json"))["last_verified"] != "S2026":
            raise ValueError("Final test stage required")
        out = verify(test)
        check_replay(a, out)
    measured = BASE / "verified" / file_digest(bench)[:16]
    week3.verify_zip(week3.read(BASE / "test_input" / week3.PLAN_NAME), bench, measured)
    reports = {c: week3.read(measured / week3.name(c)) for c in week3.MODELS}
    state = week3.read(out / "progress.json")
    stats = week3.read(out / "stats/bootstrap__test.json")
    with (out / "inference.csv").open(encoding="utf-8", newline="") as stream:
        costs = inference_costs(csv.DictReader(stream))
    with (out / "stats/pairs__test.csv").open(encoding="utf-8-sig", newline="") as stream:
        pairs = sum(1 for _ in csv.DictReader(stream))
    if pairs != len(week3_eval.codes("S2026")) * sum(week3_eval.COUNTS[v] for v in VARIANTS[1:]):
        raise ValueError("Incomplete paired table")
    with (DATA / "demo_dev.csv").open(encoding="utf-8", newline="") as stream:
        demo = list(csv.DictReader(stream))
    for code, report in reports.items():
        expected = [(r["item_id"], r["condition"], r[code]) for r in demo]
        if [(r["item_id"], r["condition"], r["pred"]) for r in report["demo"]] != expected:
            raise ValueError(f"Demo prediction changed: {code}")
    attempts = [x for x in state["attempts"] if x["returncode"] == 0]
    if (sorted(x["step"] for x in attempts) != sorted(state["completed"])
            or any(not 0 < x["wall_seconds"] < math.inf for x in attempts)):
        raise ValueError("Recorded process times do not cover the completed steps")
    times = {mode: round(sum(run["wall_s"] for r in reports.values()
                             for run in r["modes"][mode]["runs"]), 6) for mode in ("natural", "forced")}
    summary = dict(
        sha256={p.name: file_digest(p) for p in (INPUT, test, bench)},
        test=week3.read(out / "verification.json"), pairs=pairs, bootstrap=stats["bootstrap"],
        G=stats["paired"]["G"], gpu=state["gpu"], cuda=state["cuda"], libraries=state["libraries"],
        test_sessions=len(state["sessions"]), inference=costs,
        behavioral_seconds=round(sum(week3.read(out / "behavioral" / f"{c}.json")["elapsed_seconds"]
                                     for c in reports), 6),
        successful_test_processes=len(attempts),
        successful_test_process_wall_seconds=round(sum(a["wall_seconds"] for a in attempts), 6),
        benchmark_timed_seconds=times, demo_predictions_matched=len(demo) * len(reports))
    write_json(DATA / "results.json", summary)
    paths = [INPUT, test, bench, ROOT / "docs/tv3_week3.md", ROOT / "configs/week3_test.json",
             ROOT / "notebooks/tv3_week3_test_kaggle.ipynb", DATA / "results.json",
             DATA / "checkpoints.csv", DATA / "demo_dev.csv", DATA / "costs.json"]
    for table in (out / "inference.csv", out / "behavioral.csv", measured / "benchmark.csv"):
        paths.append(shutil.copyfile(table, DATA / table.name))
    write_archive(DEST, {p.relative_to(ROOT).as_posix(): p for p in paths})
    print(f"Verified {pairs} pairs and {len(reports)} benchmarks.\n{DEST}\nSHA-256 {file_digest(DEST)}")


if __name__ == "__main__":
    build()
