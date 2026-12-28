"""Build a private Kaggle test bundle, or reconstruct the verified TV3 handoff after download."""
import argparse
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.src.week3_protocol import settings
from quant import week3_eval as sweep
from quant.week3 import MODELS, PLAN_NAME, read
from scripts.build_tv1_week3 import write_archive
from scripts.build_tv3_week3 import FILES, prepare
from vi_typo_calib.data import VARIANTS, file_digest, write_json

BASE = ROOT / "outputs/week3/tv3"
DEST = ROOT / "dist/vi-typo-calib-tv3-week3-test.zip"
TOKENIZER = ROOT / ".cache/raw/tokenizer.json"
EXTRA = (
    "configs/week3_test.json", "quant/week3_eval.py", "eval/src/week3_protocol.py",
    "eval/src/qa_checks.py", "eval/src/paired_metrics.py", "eval/src/stats_bootstrap.py",
    "eval/results/diagnostics/day14_gate.json", "eval/data/belebele_vie.parquet",
    "eval/data/split_summary.json", "vi_typo_calib/week1.py", "vi_typo_calib/noise.py",
    "data/tv2/version.json", "data/tv2/week2_manifest_refs.json", "data/tv2/week2/behavioral_inputs.jsonl",
)


def build(dest=DEST, stage=BASE/"test_input"):
    if dest.suffix.lower() != ".zip":
        raise ValueError("Expected a ZIP file")
    policy, cfg = settings(True)
    plan = prepare(stage)
    report = sweep.preflight(plan, cfg, TOKENIZER)
    report["execution_id"] = sweep.execution_id(plan, policy)
    write_json(stage/"preflight.json", report)
    (stage/"eval_test.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False),
                                        encoding="utf-8", newline="\n")
    files = {name: ROOT/name for name in FILES + EXTRA}
    files.update({"data/tv2/"+name: ROOT/"data/tv2"/name for name in read(ROOT/"data/tv2/version.json")["sha256"]})
    files.update({name: stage/name for name in (PLAN_NAME, "costs.json", "demo_dev.csv", "checkpoints.csv")})
    files["week3_inputs/tokenizer.json"] = TOKENIZER
    files["week3_inputs/preflight.json"] = stage/"preflight.json"
    files["eval/config/eval_test.yaml"] = stage/"eval_test.yaml"
    write_archive(dest, files, kaggle_input=True)
    print(f"Private test bundle: {dest}\nSHA-256 {file_digest(dest)}\n{report}")


def verify(archive, base=BASE):
    """Read the expected member names only. Do not install or execute code from a downloaded ZIP."""
    policy, cfg = settings(True)
    plan = prepare(base/"test_input")
    key = file_digest(archive)
    out = base/"verified_test"/key[:16]
    with ZipFile(archive) as z:
        def fetch(name):
            if z.namelist().count(name) != 1 or z.getinfo(name).file_size > 5_000_000:
                raise ValueError(f"Missing, duplicate or oversized member: {name}")
            return z.read(name)

        state = json.loads(fetch("progress.json"))
        if (state["execution_id"] != sweep.execution_id(plan, policy)
                or state["status"] not in ("complete", "stage_complete")
                or json.loads(fetch("authorization.json")) != policy["test_decision"]
                or yaml.safe_load(fetch("eval_test.yaml")) != cfg):
            raise ValueError("Wrong protocol, code, configuration or incomplete stage")
        stage = state["last_verified"]
        slots = {f"{c}.{k}": sweep.files_for(c, k) for c in sweep.codes(stage)
                 for k in (*VARIANTS, "behavioral") if k != "behavioral" or c in MODELS}
        if set(state["completed"]) != set(slots):
            raise ValueError("Unexpected slots in the Kaggle output")
        for step, files in slots.items():
            for name in files:
                p = out/name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(fetch(name))
            if state["completed"][step] != {name: file_digest(out/name) for name in files}:
                raise ValueError(f"Invalid output hash for {step}")
    result = sweep.validate(out, plan, cfg, stage, out)
    if result != state["summary"]:
        raise ValueError("Kaggle summary does not match raw data")
    if stage == "S2026":
        sweep.statistics(out/"per_item", cfg, out/"stats")
    write_json(out/"progress.json", state)
    write_json(out/"verification.json", dict(result, stage=stage, archive_sha256=key))
    print(f"Verified {stage}: {result}\n{out}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--output", type=Path, default=DEST)
    group.add_argument("--verify-zip", type=Path)
    args = ap.parse_args()
    if args.verify_zip:
        verify(args.verify_zip)
    else:
        build(args.output)
