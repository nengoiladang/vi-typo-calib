"""Build TV1's paired R/S dev table after TV4 supplies all six production runs."""

import argparse
import json
import sys
from pathlib import Path
from statistics import fmean, stdev

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.src.data_belebele import check_dataset
from eval.src.prompt import load_config
from eval.src.qa_checks import run as check_predictions
from vi_typo_calib.data import NOISE_TYPES, VARIANTS, file_digest, read_jsonl, write_json


def compare_seed(random, sensitive):
    """Inputs are {condition: {item_id: correct}}. All metrics are proportions."""
    for kind in VARIANTS:
        ids = random[kind].keys()
        if not ids or ids != sensitive[kind].keys() or not ids <= random["clean"].keys():
            raise ValueError(f"Expected identical, nonempty paired dev IDs for {kind}")
    result = {"clean_n": len(random["clean"]), "clean_R": fmean(random["clean"].values()),
              "clean_S": fmean(sensitive["clean"].values())}
    for kind in NOISE_TYPES:
        r, s = random[kind], sensitive[kind]
        clean_r = fmean(random["clean"][i] for i in r)
        clean_s = fmean(sensitive["clean"][i] for i in r)
        wins = sum(s[i] > r[i] for i in r)
        losses = sum(s[i] < r[i] for i in r)
        gain = (wins - losses) / len(r)
        result[kind] = {"n": len(r), "clean_R": clean_r, "clean_S": clean_s,
                        "noisy_R": fmean(r.values()), "noisy_S": fmean(s.values()),
                        "only_S_correct": wins, "only_R_correct": losses,
                        "G_T": gain, "B_T": gain - (clean_s - clean_r)}
    result["G"] = fmean(result[k]["G_T"] for k in NOISE_TYPES)
    return result


def compare_dev(directory):
    cfg = load_config()
    seeds = cfg["evaluation"]["seeds"]
    if seeds != [17, 42, 2026]:
        raise ValueError("Expected the three TV1 calibration seeds")
    methods = ("mixed_random", "mixed_sensitive")
    expected = {f"{method}__seed-{seed}__{kind}__dev.meta.json"
                for method in methods for seed in seeds for kind in VARIANTS}
    present = {p.name for p in directory.glob("*__dev.meta.json")}
    metadata = {}
    for name in sorted(expected & present):
        meta = json.loads((directory / name).read_text(encoding="utf-8"))
        if meta.get("trial_run") is not False or meta.get("synthetic_run") is not False:
            raise ValueError(f"Expected a production dev checkpoint, found trial or unverified run: {name}")
        metadata[name] = meta
    missing = sorted(expected - present)
    if missing:
        raise ValueError(f"Missing {len(missing)}/{len(expected)} R/S dev runs, first missing: {missing[0]}")

    dataset = ROOT / cfg["data"]["parquet"]
    version = check_dataset(dataset, ROOT / cfg["data"]["tv2_dir"])
    qa = check_predictions(directory, dataset, cfg, "dev")
    if not qa["ok"] or qa["synthetic_run"]:
        raise ValueError("TV4 dev QA failed or predictions are synthetic")

    by_seed, checkpoints = {}, {}
    for seed in seeds:
        tables = []
        for method in methods:
            name = f"{method}__seed-{seed}"
            table = {}
            for kind in VARIANTS:
                key = f"{name}__{kind}__dev"
                meta = metadata[f"{key}.meta.json"]
                identity = (meta["config_id"], meta["seed"], meta["condition"], meta["split"])
                if (identity != (method, seed, kind, "dev")
                        or not meta["quant_run_id"] or meta["tv2_data_status"] != version["tv2_version_status"]):
                    raise ValueError(f"Expected production dev results on the current release: {key}")
                if checkpoints.setdefault(name, meta["quant_run_id"]) != meta["quant_run_id"]:
                    raise ValueError(f"Checkpoint changed between conditions: {name}")
                rows = read_jsonl(directory / f"{key}.jsonl")
                table[kind] = {r["item_id"]: int(r["correct"]) for r in rows}
            tables.append(table)
        by_seed[seed] = compare_seed(*tables)
    if len(set(checkpoints.values())) != 6:
        raise ValueError("Expected six distinct R/S checkpoints")
    gains = [s["G"] for s in by_seed.values()]
    return {"split": "dev", "data_status": version["tv2_version_status"],
            "data_sha256": file_digest(dataset), "quant_run_ids": checkpoints,
            "by_seed": by_seed, "G": fmean(gains), "G_sample_sd": stdev(gains)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/week2/tv1/rs_dev.json")
    args = parser.parse_args()
    try:
        report = compare_dev(args.dev_dir)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    write_json(args.output, report)
    print(json.dumps(report, indent=2))
