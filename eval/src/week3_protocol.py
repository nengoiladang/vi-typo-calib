"""Enable only the authorized Week 3 test overlay. Keep the Day 14 snapshot reproducible."""
from datetime import datetime
import json
from pathlib import Path

from eval.src.prompt import compute_prompt_hash, load_config
from vi_typo_calib.data import digest, file_digest

ROOT = Path(__file__).resolve().parents[2]
DECISION = ROOT / "configs/week3_test.json"
COUNTS = {"clean": 711, "strip_diacritics": 709, "swap_adjacent": 703}


def authorize(policy, cfg, decision, allow_test):
    if (allow_test is not True or decision.get("test_authorized") is not True
            or decision.get("decision") != "week3-test-v1"
            or decision.get("evaluation") != {"active_split": "test", "allow_test_eval": True}
            or decision.get("day14_protocol_digest") != digest(policy)
            or decision.get("base_eval_digest") != digest(cfg)
            or not all(isinstance(decision.get(k), str) and decision[k].strip()
                       for k in ("operator", "confirmed_by", "recorded_at"))
            or datetime.fromisoformat(decision["recorded_at"]).utcoffset() is None):
        raise PermissionError("Week 3 requires the recorded test decision, frozen protocol and --allow_test")
    active = dict(cfg, evaluation={**cfg["evaluation"], **decision["evaluation"]},
                  paths=dict(cfg["paths"], per_item="outputs/week3/tv3/test/per_item"))
    return dict(policy, test_authorized=True, test_decision=decision), active


def settings(allow_test):
    policy = json.loads((ROOT / "configs/day14_protocol.json").read_bytes())
    decision = json.loads(DECISION.read_bytes())
    policy, cfg = authorize(policy, load_config(), decision, allow_test)
    gate = json.loads((ROOT / "eval/results/diagnostics/day14_gate.json").read_bytes())
    spec = gate["frozen_protocol_spec"]
    tv2 = ROOT / cfg["data"]["tv2_dir"]
    expected = {tv2 / "version.json": "tv2_version_sha256", tv2 / "test.jsonl": "tv2_test_jsonl_sha256",
                tv2 / "test_manifest.jsonl": "tv2_test_manifest_sha256",
                tv2 / "active_manifest.jsonl": "tv2_active_manifest_sha256",
                tv2 / "week2_manifest_refs.json": "manifest_refs_sha256",
                ROOT / cfg["data"]["parquet"]: "parquet_sha256"}
    if (gate["gate_passed"] is not True or not gate["reload_verification"]["all_ok"]
            or any(file_digest(path) != spec[key] for path, key in expected.items())
            or spec["active_counts"]["test"] != COUNTS or spec["scoring"] != cfg["scoring"]
            or spec["prompt_hash"] != compute_prompt_hash(cfg) or spec["model_revision"] != policy["revision"]
            or spec["tv2_version_sha256"] != policy["tv2_version_sha256"]
            or file_digest(tv2/"week2/behavioral_inputs.jsonl") != policy["behavioral"]["inputs_sha256"]):
        raise ValueError("Week 3 inputs differ from the verified Day 14 release")
    return policy, cfg
