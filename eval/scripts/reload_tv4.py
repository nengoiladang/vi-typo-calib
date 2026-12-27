"""Replay S17 clean on exactly seven dev batches, or verify and import that replay on CPU."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.src import run_eval, week2_quality
from eval.src.prompt import load_config
from quant.checkpoint import validate_handoff
from vi_typo_calib.data import digest, file_digest, read_jsonl, write_json

CURRENT = ROOT / "eval/results/current"
RESULTS = CURRENT / "per_item"
DEST = ROOT / "eval/results/reload_check"
KEY = run_eval.run_key("mixed_sensitive", 17, "clean", "dev")
N = 56
FILES = [KEY + ext for ext in (".meta.json", ".jsonl", ".csv")] + ["checkpoint_audit.json"]


def read(path):
    return json.loads(path.read_bytes())


def check_reference():
    cfg = load_config()
    if cfg["evaluation"]["allow_test_eval"] is not False or cfg["evaluation"]["active_split"] != "dev":
        raise ValueError("Week 2 requires dev and a locked test split")
    report = week2_quality.build_quality_report(RESULTS, ROOT / cfg["data"]["parquet"], cfg, quant_dir=CURRENT)
    if not report["all_runs_valid"] or report["matched_tv3_manifests"] != 9 or not report["frozen_release_verified"]:
        raise ValueError("Invalid reference predictions or TV3 handoff")
    print("Verified 30 dev runs and 9 manifest identities. Test locked.")
    return cfg


def find_checkpoints(inputs, cfg):
    """Only consider attached production checkpoints matching the reviewed run IDs."""
    refs = week2_quality.tv3_handoffs(CURRENT, cfg["evaluation"]["seeds"])
    found, audit = {}, {}
    for path in sorted(inputs.rglob("run_meta.json")):
        ckpt = path.parent / "checkpoint"
        if not (ckpt / "model.safetensors").is_file():
            continue
        m = read(path)
        key = m.get("method"), m.get("seed")
        if key not in refs or m.get("status") != "complete":
            continue
        ref = refs[key][1]
        if m.get("run_id") != ref["run_id"]:
            continue
        if any(m.get(k) != ref[k] for k in ("manifest_sha256", "checkpoint_files_sha256", "quantization", "audit")):
            raise ValueError(f"Changed handoff: {path}")
        # Validate packed integer tensor headers and actual bytes, including tokenizer files.
        checked = validate_handoff(ckpt, cfg["model"]["model_id"], cfg["model"]["revision"], allow_trial=False)
        audit[ref["run_id"]] = checked["checkpoint_files_sha256"]
        found[key] = ckpt
    if ("mixed_sensitive", 17) not in found:
        raise FileNotFoundError("Thiếu S17. Gắn Output TV3 có mixed_sensitive.seed-17/run_meta.json "
                                "và checkpoint/model.safetensors. ZIP reports chỉ chứa log.")
    print(f"Verified {len(audit)}/9 sets of checkpoint files.")
    return found["mixed_sensitive", 17], audit


def verify_execution(meta):
    """Rebuild the run_eval execution digest, including the actual Kaggle checkpoint path."""
    cfg = load_config()
    fields = ("model_id", "model_revision", "checkpoint_path", "backend", "dtype", "quantization_config",
              "synthetic_run", "chat_template_sha256", "tokenizer_class", "tokenizer_vocab_sha256",
              "checkpoint_files_sha256", "quant_run_id", "calibration_seed", "trial_run")
    identity = dict(model=cfg["model"], scoring=cfg["scoring"], libraries=meta["libraries"],
                    batch_size=meta["batch_size"], backend={k: meta[k] for k in fields})
    names = ("run_eval.py", "scoring.py", "prompt.py", "data_belebele.py")
    # The notebook bundle preserves the source checkout's line endings.
    sources = {n: (ROOT / "eval/src" / n).read_bytes() for n in names}
    for newline in (None, b"\r\n", b"\n"):
        code = {}
        for name, raw in sources.items():
            if newline:
                raw = raw.replace(b"\r\n", b"\n").replace(b"\n", newline)
            code[name] = hashlib.sha256(raw).hexdigest()
        if digest(dict(identity, code=code)) == meta["execution_sha256"]:
            return code
    raise ValueError("Replay execution digest differs from this evaluator or configuration")


def validate_replay(folder):
    meta = read(folder / FILES[0])
    full = read(RESULTS / FILES[0])
    audit = read(folder / FILES[3])
    expected = {r["run_id"]: r["checkpoint_files_sha256"]
                for _, r in week2_quality.tv3_handoffs(CURRENT, [17, 42, 2026]).values()}
    if (full["quant_run_id"] not in audit or any(expected.get(k) != v for k, v in audit.items())
            or any(meta.get(k) != full[k] for k in ("config_id", "seed", "condition", "split", "batch_size",
                "dtype", "chat_template_sha256", "tokenizer_vocab_sha256", "quantization_config"))
            or meta["csv_sha256"] != file_digest(folder / FILES[2]) or not meta["device"].startswith("cuda")
            or meta["n_items"] != N or meta["n_truncated"] != 0):
        raise ValueError("Invalid replay metadata, CSV or weight audit")
    rows = list(read_jsonl(folder / FILES[1]))
    ids = [r["item_id"] for r in rows]
    if ids != [r["item_id"] for r in read_jsonl(RESULTS / FILES[1])][:N] or digest(ids) != meta["item_ids_sha256"]:
        raise ValueError("Expected first 56 clean dev IDs in original order")
    if sum(row["correct"] for row in rows) / N != meta["accuracy"]:
        raise ValueError("Replay accuracy differs from saved predictions")
    with (folder / FILES[2]).open(encoding="utf-8-sig", newline="") as stream:
        if list(csv.DictReader(stream)) != [{k: str(v) for k, v in row.items()} for row in rows]:
            raise ValueError("Replay CSV and JSONL disagree")
    verify_execution(meta)
    check = week2_quality.verify_reload_runs(RESULTS, folder, min_items=N)
    print(json.dumps(check, ensure_ascii=False))
    if not check["all_ok"] or check["checked"] != 1:
        raise ValueError("Reload failed. Keep test locked.")
    return check


def import_replay(archive):
    # Never import a gate decision from outside the workspace. Recompute it from raw predictions.
    stage = ROOT / "outputs/week2/replay" / file_digest(archive)[:16]
    stage.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as z:
        for name in FILES:
            if z.namelist().count("reload_check/" + name) != 1:
                raise ValueError(f"Missing or duplicated replay file: {name}")
            member = z.getinfo("reload_check/" + name)
            if member.file_size > 2_000_000:
                raise ValueError(f"Unexpected file size: {name}")
            (stage / name).write_bytes(z.read(member))
    check = validate_replay(stage)
    meta = read(stage / FILES[0])
    audit = read(stage / FILES[3])
    evidence = dict(archive_sha256=file_digest(archive),
                    files_sha256={name: file_digest(stage / name) for name in FILES},
                    reference_jsonl_sha256=file_digest(RESULTS / FILES[1]),
                    evaluator_sha256=verify_execution(meta), execution_sha256=meta["execution_sha256"],
                    checkpoint_sets_matched=len(audit), checkpoint_files_matched=sum(map(len, audit.values())),
                    verification=check)
    DEST.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        shutil.copyfile(stage / name, DEST / name)
    write_json(DEST / "import.json", evidence)
    week2_quality.main(["--quant-dir", str(CURRENT), "--strict-exit"])


def replay(inputs, archive):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Hãy bật GPU T4 trong Kaggle.")
    ckpt, audit = find_checkpoints(inputs, load_config())
    DEST.mkdir(exist_ok=True, parents=True)
    write_json(DEST / FILES[3], audit)
    run_eval.main(["--config_id", "mixed_sensitive", "--seed", "17", "--condition", "clean",
                   "--split", "dev", "--checkpoint", str(ckpt), "--device", "cuda:0",
                   "--limit", str(N), "--output_dir", str(DEST)])
    check = week2_quality.verify_reload_runs(RESULTS, DEST, min_items=N)
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as z:
        for name in FILES:
            z.write(DEST / name, "reload_check/" + name)
        z.writestr("verification.json", json.dumps(check, indent=2))
    print("Output", archive)
    validate_replay(DEST)
    week2_quality.main(["--quant-dir", str(CURRENT), "--strict-exit"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--inputs", type=Path, help="Mounted Kaggle output directory containing TV3 checkpoints")
    mode.add_argument("--import-zip", type=Path, help="Recheck the raw replay on CPU and update Day 14")
    parser.add_argument("--output", type=Path, default=Path("/kaggle/working/tv4_reload.zip"))
    args = parser.parse_args()
    check_reference()
    if args.inputs:
        replay(args.inputs, args.output)
    elif args.import_zip:
        import_replay(args.import_zip)
