"""Fresh week 3 S17 test run. The GPU package contains no prior test predictions."""
import argparse
import csv
import json
import math
from pathlib import Path
import subprocess
import sys
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.src.data_belebele import check_dataset, load_split
from eval.src.prompt import compute_prompt_hash, load_config
from eval.src.run_eval import run_key, validate_saved_rows
from eval.src.week3_protocol import COUNTS, settings
from quant.checkpoint import validate_handoff
from vi_typo_calib.data import VARIANTS, digest, file_digest, read_jsonl, write_json

MARKER = "tv4_week3_s17.json"
CONFIG = ROOT / "eval/config/eval_test.yaml"
PARQUET = ROOT / "eval/data/belebele_vie.parquet"
METHOD = "mixed_sensitive"
SEED = 17
KEYS = {kind: run_key(METHOD, SEED, kind, "test") for kind in VARIANTS}
FILES = [key + ext for key in KEYS.values() for ext in (".meta.json", ".jsonl", ".csv")]
EXTRA = ["session.json", "packages.txt"]


def read(path):
    return json.loads(path.read_bytes())


def preflight():
    policy, cfg = settings(True)
    if load_config(CONFIG) != cfg:
        raise ValueError("Test configuration differs from the authorized overlay")
    summary = check_dataset(PARQUET, ROOT / cfg["data"]["tv2_dir"])
    if summary["tv2_version_status"] != "frozen" or compute_prompt_hash(cfg) != policy["prompt_hash"]:
        raise ValueError("Unexpected dataset or prompt")
    items = {k: load_split(PARQUET, "test", k) for k in VARIANTS}
    if {k: len(v) for k, v in items.items()} != COUNTS:
        raise ValueError("Wrong test denominators")
    ref = read(ROOT / MARKER)
    if (ref["method"], ref["seed"], ref["model_revision"]) != (METHOD, SEED, policy["revision"]):
        raise ValueError("Expected production S17")
    return cfg, ref, items


def locate(inputs, ref):
    candidates = []
    for path in inputs.rglob("run_meta.json"):
        ckpt = path.parent / "checkpoint"
        if not (ckpt / "model.safetensors").is_file():
            continue
        m = read(path)
        if m.get("run_id") != ref["run_id"]:
            continue
        if m.get("status") != "complete" or any(m.get(k) != v for k, v in ref.items()):
            raise ValueError(f"Changed S17 metadata in {path}")
        candidates.append(ckpt)
    if len(candidates) != 1:
        raise FileNotFoundError(f"Tìm thấy {len(candidates)} bản S17. Gắn đúng một Output TV3 tuần 2 "
                                "có mixed_sensitive.seed-17/run_meta.json và checkpoint/model.safetensors.")
    return candidates[0]


def validate_run(folder, kind, items, cfg, ref):
    key = KEYS[kind]
    meta = read(folder / (key + ".meta.json"))
    rows = read_jsonl(folder / (key + ".jsonl"))
    ids = [i["item_id"] for i in items]
    expected = dict(config_id=METHOD, seed=SEED, condition=kind, split="test", status="complete",
                    model_id=ref["model_id"], model_revision=ref["model_revision"],
                    quant_run_id=ref["run_id"], checkpoint_files_sha256=ref["checkpoint_files_sha256"],
                    calibration_seed=SEED, synthetic_run=False, trial_run=False, tv2_data_status="frozen",
                    n_items=COUNTS[kind], n_truncated=0, resumed_rows=0, recovered_partial_line=False,
                    backend="transformers", device="cuda:0", dtype="bfloat16", batch_size=cfg["scoring"]["batch_size"],
                    prompt_hash=compute_prompt_hash(cfg), data_sha256=file_digest(PARQUET),
                    jsonl_sha256=file_digest(folder / (key + ".jsonl")), csv_sha256=file_digest(folder / (key + ".csv")),
                    item_ids_sha256=digest(ids))
    for field, value in expected.items():
        if meta.get(field) != value:
            raise ValueError(f"{key}: wrong {field}")
    if (not meta["gpu"] or meta["gpu"] == "CPU" or [r["item_id"] for r in rows] != ids
            or not 0 < meta["elapsed_seconds"] < math.inf or not 0 < meta["peak_vram_allocated_mb"] < math.inf
            or meta["accuracy"] != sum(r["correct"] for r in rows) / len(ids)):
        raise ValueError(f"Invalid GPU metadata or ID coverage for {key}")
    validate_saved_rows(rows, items, meta)
    with (folder / (key + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        if list(csv.DictReader(f)) != [{k: str(v) for k, v in r.items()} for r in rows]:
            raise ValueError(f"CSV and JSONL disagree for {key}")
    return meta


def run(inputs, output):
    import torch
    cfg, ref, items = preflight()
    path = locate(inputs, ref)
    if not torch.cuda.is_available():
        raise RuntimeError("Bật GPU T4 trên Kaggle.")
    checked = validate_handoff(path, ref["model_id"], ref["model_revision"], allow_trial=False)
    if checked["checkpoint_files_sha256"] != ref["checkpoint_files_sha256"]:
        raise ValueError("S17 files differ from the production checkpoint")
    folder = ROOT / "fresh_s17"
    folder.mkdir(exist_ok=False)
    env = dict(input_manifest=file_digest(ROOT / "SHA256SUMS"), checkpoint=ref["run_id"],
               gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda, counts=COUNTS)
    for kind in VARIANTS:
        print(f"S17 · {kind} · {COUNTS[kind]} câu", flush=True)
        cmd = [sys.executable, "-u", "-m", "eval.src.run_eval", "--config", str(CONFIG),
               "--config_id", METHOD, "--seed", str(SEED), "--condition", kind, "--split", "test",
               "--allow_test", "--checkpoint", str(path), "--device", "cuda:0", "--output_dir", str(folder)]
        subprocess.run(cmd, cwd=ROOT, check=True)
        validate_run(folder, kind, items[kind], cfg, ref)
    (folder / "packages.txt").write_bytes(subprocess.check_output([sys.executable, "-m", "pip", "freeze"]))
    write_json(folder / "session.json", env)
    tmp = output.with_suffix(".tmp")
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as z:
        for name in FILES + EXTRA:
            z.write(folder / name, name)
    with ZipFile(tmp) as z:
        if z.testzip():
            raise ValueError("Corrupt replay ZIP")
    tmp.replace(output)
    print(f"Đủ {sum(COUNTS.values())} dự đoán mới. Tải về để đối chiếu với TV3.\n{output}\n{file_digest(output)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--inputs", type=Path)
    parser.add_argument("--output", type=Path, default=Path("/kaggle/working/tv4_week3_replay.zip"))
    args = parser.parse_args()
    if args.check:
        preflight()
        print("S17 test OK", COUNTS)
    else:
        run(args.inputs, args.output)
