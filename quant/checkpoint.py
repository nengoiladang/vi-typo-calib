"""CPU-readable evidence that a saved checkpoint really contains compressed W4A16 weights."""

import json
from pathlib import Path

from vi_typo_calib.data import file_digest


def validate_checkpoint(directory, quant_cfg, expected_hashes=None):
    root = Path(directory)
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    qc = config.get("quantization_config") or {}
    if qc.get("quant_method") != "compressed-tensors" or qc.get("quantization_status") != "compressed":
        raise ValueError("Checkpoint is not a compressed-tensors compressed checkpoint")
    if qc.get("format") != "pack-quantized":
        raise ValueError("Checkpoint must use packed integer weights")
    groups = qc.get("config_groups") or {}
    if not groups or qc.get("kv_cache_scheme") is not None:
        raise ValueError("Missing quantization groups or unexpected quantized KV cache")
    if set(qc.get("ignore", [])) != set(quant_cfg["ignore"]):
        raise ValueError("Checkpoint ignored layers differ from the AWQ protocol")
    for group in groups.values():
        w = group.get("weights") or {}
        wanted = {"num_bits": 4, "type": "int", "strategy": "group",
                  "group_size": quant_cfg["group_size"], "symmetric": quant_cfg["symmetric"]}
        if any(w.get(k) != v for k, v in wanted.items()) or w.get("dynamic", False):
            raise ValueError("Checkpoint weight quantization differs from configured W4A16")
        if group.get("input_activations") is not None or group.get("output_activations") is not None:
            raise ValueError("W4A16 must keep activations unquantized")
        if set(group.get("targets", [])) != set(quant_cfg["targets"]):
            raise ValueError("Checkpoint targets differ from the AWQ protocol")
    weights = sorted(root.glob("*.safetensors"))
    if not weights:
        raise ValueError("Checkpoint contains no safetensors weights")
    # Check headers only: this does not load weights onto CPU or GPU.
    from safetensors import safe_open
    names = set()
    for path in weights:
        with safe_open(str(path), framework="pt", device="cpu") as tensors:
            names.update(tensors.keys())
    if not any(n.endswith(".weight_packed") for n in names):
        raise ValueError("Checkpoint has no packed weights; a config alone is not proof of W4A16")
    if not any(n.endswith(".weight_scale") for n in names):
        raise ValueError("Checkpoint has no quantization scales")
    hashes = {p.relative_to(root).as_posix(): file_digest(p) for p in sorted(root.rglob("*"))
              if p.is_file() and p.suffix in (".json", ".safetensors", ".txt", ".model")}
    if expected_hashes is not None and hashes != expected_hashes:
        raise ValueError("Checkpoint file hashes changed or files are missing")
    return {"quantization_config": qc, "checkpoint_files_sha256": hashes}


def validate_handoff(directory, model_id, revision, *, allow_trial=True):
    """TV4 consumes a completed TV3 run and the exact saved checkpoint, including tokenizer."""
    root = Path(directory)
    meta = json.loads((root.parent / "run_meta.json").read_text(encoding="utf-8"))
    if meta.get("status") != "complete" or not (meta.get("reload_verification") or {}).get("reload_verified"):
        raise ValueError("TV3 handoff requires a complete run with verified reload")
    if meta.get("model_id") != model_id or meta.get("model_revision") != revision:
        raise ValueError("TV3 checkpoint and TV4 reference must use the same pinned model revision")
    if meta.get("audit", {}).get("synthetic_run") or (not allow_trial and meta.get("audit", {}).get("trial_run")):
        raise ValueError("Synthetic/trial checkpoint is not allowed for this evaluation")
    if not meta.get("checkpoint_files_sha256"):
        raise ValueError("TV3 handoff is missing checkpoint hashes")
    checked = validate_checkpoint(root, meta["quantization"], meta["checkpoint_files_sha256"])
    return {**checked, "run_id": meta["run_id"], "model_revision": meta["model_revision"],
            "method": meta["method"], "seed": meta["seed"], "trial_run": meta["audit"]["trial_run"]}
