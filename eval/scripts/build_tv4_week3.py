"""Build the private, reference-free Kaggle input and verify fresh S17 outputs on CPU."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.scripts import tv4_replay as replay
from eval.scripts.reload_tv4 import verify_execution
from eval.src.data_belebele import load_split
from eval.src.week2_quality import verify_reload_runs
from eval.src.week3_protocol import COUNTS, settings
from scripts.build_tv1_week3 import write_archive
from vi_typo_calib.data import file_digest, write_json

WORK = ROOT / "outputs/week3/tv4"
INPUT = ROOT / "dist/vi-typo-calib-tv4-week3.zip"
S17 = ROOT / "eval/results/current/quant/mixed_sensitive.seed-17/run_meta.json"
SOURCES = (
    "requirements-kaggle.txt", "requirements-tv3-kaggle.txt", "eval/config/eval.yaml",
    "configs/day14_protocol.json", "configs/week3_test.json", "eval/results/diagnostics/day14_gate.json",
    "eval/data/belebele_vie.parquet", "eval/data/split_summary.json", "eval/scripts/tv4_replay.py",
    "eval/__init__.py", "eval/src/__init__.py", "eval/src/data_belebele.py", "eval/src/prompt.py",
    "eval/src/run_eval.py", "eval/src/scoring.py", "eval/src/week3_protocol.py",
    "quant/__init__.py", "quant/checkpoint.py", "vi_typo_calib/__init__.py",
    "vi_typo_calib/data.py", "vi_typo_calib/review.py", "data/tv2/version.json",
    "data/tv2/week2_manifest_refs.json", "data/tv2/week2/behavioral_inputs.jsonl",
)


def checkpoint_identity():
    meta = replay.read(S17)
    return {key: meta[key] for key in ("model_id", "model_revision", "method", "seed", "run_id",
                                        "manifest_sha256", "quantization", "audit", "checkpoint_files_sha256")}


def build(dest=INPUT, stage=WORK / "input"):
    _, cfg = settings(True)
    stage.mkdir(parents=True, exist_ok=True)
    write_json(stage / replay.MARKER, checkpoint_identity())
    (stage / "eval_test.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False),
                                         encoding="utf-8", newline="\n")
    paths = {name: ROOT / name for name in SOURCES}
    paths.update({"data/tv2/" + name: ROOT / "data/tv2" / name for name in
                  replay.read(ROOT / "data/tv2/version.json")["sha256"]})
    paths["eval/config/eval_test.yaml"] = stage / "eval_test.yaml"
    paths[replay.MARKER] = stage / replay.MARKER
    write_archive(dest, paths, kaggle_input=True)
    with ZipFile(dest) as z:
        print("SHA256SUMS", hashlib.sha256(z.read("SHA256SUMS")).hexdigest())
    print(dest, file_digest(dest))


def compare(folder, reference):
    """Use the existing TV4 tolerance. Do not use the downloaded ZIP's verdict."""
    _, cfg = settings(True)
    ref = checkpoint_identity()
    equal = ("protocol_version", "model_id", "model_revision", "tokenizer_class", "tokenizer_vocab_sha256",
             "chat_template_sha256", "padding_side", "max_input_tokens", "quantization_config",
             "quant_run_id", "batch_size", "device", "data_sha256", "item_ids_sha256", "prompt_hash")
    for kind, key in replay.KEYS.items():
        original = replay.read(reference / (key + ".meta.json"))
        meta = replay.validate_run(folder, kind, load_split(replay.PARQUET, "test", kind), cfg, ref)
        if (any(meta[k] != original[k] for k in equal)
                or datetime.fromisoformat(meta["started_at_utc"]) <= datetime.fromisoformat(original["finished_at_utc"])
                or datetime.fromisoformat(meta["finished_at_utc"]) <= datetime.fromisoformat(meta["started_at_utc"])):
            raise ValueError(f"Not a new S17 execution with the same parameters: {kind}")
        verify_execution(meta)
    report = verify_reload_runs(reference, folder, split="test", min_items=min(COUNTS.values()), max_logp_tol=0.01)
    if (report["checked"] != 3 or not report["all_ok"]
            or {r["condition"]: r["n_reloaded_items"] for r in report["runs"]} != COUNTS):
        raise ValueError(f"Replay did not reproduce the reference: {report}")
    return report


def verify(archive, reference, bundle=INPUT):
    sha = file_digest(archive)
    folder = WORK / "replay" / sha[:16]
    folder.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as z:
        if sorted(z.namelist()) != sorted(replay.FILES + replay.EXTRA):
            raise ValueError("Incomplete, unexpected or duplicate replay files")
        for name in replay.FILES + replay.EXTRA:
            if not 0 < z.getinfo(name).file_size < 2_000_000:
                raise ValueError(f"Unexpected replay size: {name}")
            (folder / name).write_bytes(z.read(name))
    session = replay.read(folder / "session.json")
    with ZipFile(bundle) as source:
        if (session["input_manifest"] != hashlib.sha256(source.read("SHA256SUMS")).hexdigest()
                or json.loads(source.read(replay.MARKER)) != checkpoint_identity()
                or session["checkpoint"] != checkpoint_identity()["run_id"] or session["counts"] != COUNTS
                or not session["cuda"] or not session["gpu"]):
            raise ValueError("Replay session does not match the TV4 input")
    report = compare(folder, reference)
    metas = [replay.read(folder / (key + ".meta.json")) for key in replay.KEYS.values()]
    if any(m["gpu"] != session["gpu"] or m["libraries"] != metas[0]["libraries"] for m in metas):
        raise ValueError("GPU or environment changed during the replay")
    return dict(status="verified", archive_sha256=sha, session=session, libraries=metas[0]["libraries"],
                execution_sha256={m["condition"]: m["execution_sha256"] for m in metas},
                reference_sha256={key: file_digest(reference / (key + ".jsonl")) for key in replay.KEYS.values()},
                verification=report)


if __name__ == "__main__":
    build()
