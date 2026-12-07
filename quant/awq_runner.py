"""AWQ W4A16 quantization runner, checkpoint saver/reloader, and dry-run verifier."""

from __future__ import annotations

import importlib
import importlib.metadata
import inspect
import json
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from vi_typo_calib.data import digest, file_digest, write_json

from .manifest_adapter import load_and_validate_manifest, load_quant_config, summarize_records

TRACKED_LIBRARIES = (
    "torch",
    "transformers",
    "tokenizers",
    "safetensors",
    "accelerate",
    "datasets",
    "llmcompressor",
    "compressed-tensors",
    "autoawq",
)


def library_versions() -> dict[str, str | None]:
    """Return installed versions for runtime and quantization libraries."""
    versions: dict[str, str | None] = {}
    for name in TRACKED_LIBRARIES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def runtime_metadata() -> dict[str, Any]:
    """Capture Python, OS, and package versions for reproducibility logs."""
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "libraries": library_versions(),
    }


def directory_size_bytes(directory: Path) -> int:
    """Total byte size of regular files under a checkpoint directory."""
    return sum(p.stat().st_size for p in directory.rglob("*") if p.is_file())


def checkpoint_file_hashes(directory: Path) -> dict[str, str]:
    """SHA-256 of config/safetensors/tokenizer files inside a checkpoint directory."""
    hashes: dict[str, str] = {}
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.suffix in (".json", ".safetensors", ".txt", ".model"):
            hashes[path.relative_to(directory).as_posix()] = file_digest(path)
    return hashes


def _import_awq_modifier():
    """Import AWQModifier across llmcompressor releases."""
    for module_name in ("llmcompressor.modifiers.awq", "llmcompressor.modifiers.transform.awq"):
        try:
            mod = importlib.import_module(module_name)
            if hasattr(mod, "AWQModifier"):
                return getattr(mod, "AWQModifier"), module_name
        except ImportError:
            continue
    raise ImportError("Could not import AWQModifier from llmcompressor; install llmcompressor>=0.5")


def _modifier_fields(cls: type) -> set[str]:
    """Extract supported field names from Pydantic modifiers (which hide fields behind **data)."""
    fields = getattr(cls, "model_fields", None) or getattr(cls, "__fields__", None)
    if isinstance(fields, dict) and fields:
        return set(fields.keys())
    return set(inspect.signature(cls.__init__).parameters)


def _instantiate_with_supported_fields(cls: type, kwargs: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    """Instantiate a modifier class, trying full kwargs first and dropping rejected keys if needed."""
    try:
        return cls(**kwargs), dict(kwargs)
    except Exception:
        known = _modifier_fields(cls)
        if known:
            filtered = {k: v for k, v in kwargs.items() if k in known}
            try:
                return cls(**filtered), filtered
            except Exception:
                pass
        working = dict(kwargs)
        for optional_key in ("offload_device", "duo_scaling", "ignore", "targets", "scheme"):
            if optional_key in working:
                candidate = {k: v for k, v in working.items() if k != optional_key}
                try:
                    return cls(**candidate), candidate
                except Exception:
                    working = candidate
        raise


def build_awq_recipe(quant_cfg: dict[str, Any]) -> tuple[list[Any], dict[str, Any]]:
    """Construct an llmcompressor AWQ W4A16 recipe compatible with the installed release."""
    AWQModifier, awq_module = _import_awq_modifier()

    scheme = quant_cfg.get("scheme", "W4A16")
    targets = quant_cfg.get("targets", ["Linear"])
    ignore = quant_cfg.get("ignore", ["lm_head"])
    duo_scaling = quant_cfg.get("duo_scaling", "both")

    awq_kwargs: dict[str, Any] = {
        "scheme": scheme,
        "targets": targets,
        "ignore": ignore,
        "duo_scaling": duo_scaling,
    }
    if quant_cfg.get("offload_to_cpu"):
        awq_kwargs["offload_device"] = "cpu"

    awq_mod, used_awq_kwargs = _instantiate_with_supported_fields(AWQModifier, awq_kwargs)
    recipe: list[Any] = [awq_mod]
    recipe_desc: list[dict[str, Any]] = [{"class": f"{awq_module}.AWQModifier", "kwargs": used_awq_kwargs}]

    has_quant_on_awq = (
        getattr(awq_mod, "scheme", None) is not None
        or getattr(awq_mod, "config_groups", None) is not None
    )
    if not has_quant_on_awq:
        from llmcompressor.modifiers.quantization import QuantizationModifier

        q_kwargs = {"targets": targets, "scheme": scheme, "ignore": ignore}
        q_mod, used_q_kwargs = _instantiate_with_supported_fields(QuantizationModifier, q_kwargs)
        recipe.append(q_mod)
        recipe_desc.append({"class": "llmcompressor.modifiers.quantization.QuantizationModifier", "kwargs": used_q_kwargs})

    return recipe, {"modifiers": recipe_desc, "configured_group_size": quant_cfg.get("group_size")}


def verify_reload_and_infer(
    checkpoint_dir: str | Path,
    *,
    model_id: str,
    model_revision: str,
    device: str = "cuda:0",
    prompt_text: str = "Thủ đô của Việt Nam là",
    cache_dir: str | None = None,
    local_files_only: bool = False,
) -> dict[str, Any]:
    """Reload a saved 4-bit checkpoint identically to TV4 and verify finite logits + generation."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ckpt = Path(checkpoint_dir)
    if not ckpt.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {ckpt}")

    use_cuda = device.startswith("cuda") and torch.cuda.is_available()
    if use_cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    try:
        tokenizer = AutoTokenizer.from_pretrained(str(ckpt), trust_remote_code=False)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            revision=model_revision,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
            trust_remote_code=False,
        )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs: dict[str, Any] = {"torch_dtype": "auto", "trust_remote_code": False}
    if use_cuda:
        load_kwargs["device_map"] = device
    model = AutoModelForCausalLM.from_pretrained(str(ckpt), **load_kwargs)
    if not use_cuda:
        model = model.to(device)
    model.eval()
    model.requires_grad_(False)
    if use_cuda:
        torch.cuda.synchronize(device)
    reload_seconds = round(time.perf_counter() - t0, 3)

    inputs = tokenizer(prompt_text, return_tensors="pt").to(device if use_cuda else "cpu")
    with torch.inference_mode():
        outputs = model(**inputs, use_cache=False)
        logits = outputs.logits
        if not torch.isfinite(logits).all():
            raise ValueError("Reloaded checkpoint produced non-finite (NaN/Inf) logits")
        gen_ids = model.generate(**inputs, max_new_tokens=16, do_sample=False)
    generated_text = tokenizer.decode(gen_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    qc = getattr(model.config, "quantization_config", None)
    dtypes = sorted({str(p.dtype).replace("torch.", "") for p in model.parameters() if p.is_floating_point()})
    peak_alloc = round(torch.cuda.max_memory_allocated(device) / 2**20, 1) if use_cuda else None
    peak_resv = round(torch.cuda.max_memory_reserved(device) / 2**20, 1) if use_cuda else None

    return {
        "reload_verified": True,
        "reload_seconds": reload_seconds,
        "reload_peak_vram_allocated_mb": peak_alloc,
        "reload_peak_vram_reserved_mb": peak_resv,
        "parameter_dtypes": dtypes,
        "quantization_config": qc.to_dict() if hasattr(qc, "to_dict") else qc,
        "finite_logits": True,
        "sample_prompt": prompt_text,
        "sample_generation": generated_text,
    }


def quantize_manifest(
    manifest_path: str | Path,
    output_dir: str | Path,
    *,
    config_path: str | Path | None = None,
    device: str = "cuda:0",
    cache_dir: str | None = None,
    local_files_only: bool = False,
    allow_synthetic: bool = False,
    allow_trial: bool = False,
    limit_sequences: int | None = None,
    offload_cpu: bool = False,
    dry_run: bool = False,
    verify_reload: bool = True,
) -> dict[str, Any]:
    """Run (or dry-run) AWQ W4A16 quantization on a validated TV1 manifest."""
    cfg = load_quant_config(config_path)
    if offload_cpu:
        cfg["quantization"]["offload_to_cpu"] = True

    manifest, records = load_and_validate_manifest(
        manifest_path,
        cfg,
        allow_synthetic=allow_synthetic,
        allow_trial=allow_trial,
        limit_sequences=limit_sequences,
    )
    audit = summarize_records(manifest, records)

    out = Path(output_dir)
    ckpt_dir = out / "checkpoint"
    meta_path = out / "run_meta.json"
    out.mkdir(parents=True, exist_ok=True)

    run_identity = {
        "protocol_version": cfg["protocol_version"],
        "method": manifest.get("method"),
        "seed": manifest.get("seed"),
        "manifest_sha256": manifest["manifest_sha256"],
        "model_id": cfg["model_id"],
        "model_revision": cfg["model_revision"],
        "quantization": cfg["quantization"],
        "selected_sequences": len(records),
        "selected_useful_tokens": audit["selected_useful_tokens"],
    }
    run_id = digest(run_identity)

    base_meta: dict[str, Any] = {
        "run_id": run_id,
        **run_identity,
        "manifest_path": str(Path(manifest_path)),
        "audit": audit,
        "runtime": runtime_metadata(),
        "device": device,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    if dry_run:
        base_meta.update(
            status="dry_run",
            finished_at_utc=datetime.now(timezone.utc).isoformat(),
            checkpoint_dir=str(ckpt_dir),
            note="Dry-run validated manifest, SHA-256, token_ids, and config without loading GPU model",
        )
        write_json(meta_path, base_meta)
        return base_meta

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    from datasets import Dataset
    from llmcompressor import oneshot
    from transformers import AutoModelForCausalLM, AutoTokenizer

    use_cuda = device.startswith("cuda") and torch.cuda.is_available()
    if device.startswith("cuda") and not use_cuda:
        raise RuntimeError(f"Requested {device} but CUDA is unavailable. Use --dry-run on CPU or run on Kaggle GPU.")

    torch.manual_seed(int(manifest.get("seed") or 17))
    torch.use_deterministic_algorithms(True, warn_only=True)

    write_json(meta_path, {**base_meta, "status": "running"})

    t_load0 = time.perf_counter()
    common_hf = {
        "revision": cfg["model_revision"],
        "cache_dir": cache_dir,
        "local_files_only": local_files_only,
        "trust_remote_code": False,
    }
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_id"], **common_hf)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = getattr(torch, cfg["dtype"])
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_id"],
        torch_dtype=dtype,
        attn_implementation=cfg["attn_implementation"],
        use_safetensors=True,
        device_map=device if use_cuda else None,
        **common_hf,
    )
    if not use_cuda:
        model = model.to(device)
    resolved_commit = getattr(model.config, "_commit_hash", None)
    if resolved_commit and resolved_commit.lower() != cfg["model_revision"].lower():
        raise ValueError(f"Loaded revision {resolved_commit} != pinned {cfg['model_revision']}")
    load_seconds = round(time.perf_counter() - t_load0, 3)

    calib_ds = Dataset.from_dict({
        "input_ids": [r["input_ids"] for r in records],
        "attention_mask": [r["attention_mask"] for r in records],
    })
    recipe, recipe_meta = build_awq_recipe(cfg["quantization"])

    if use_cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    t_quant0 = time.perf_counter()
    oneshot_sig = inspect.signature(oneshot)
    oneshot_kwargs: dict[str, Any] = {
        "model": model,
        "dataset": calib_ds,
        "recipe": recipe,
        "max_seq_length": int(cfg["max_sequence_tokens"]),
        "num_calibration_samples": len(records),
    }
    if "tokenizer" in oneshot_sig.parameters:
        oneshot_kwargs["tokenizer"] = tokenizer
    if "shuffle_calibration_samples" in oneshot_sig.parameters:
        oneshot_kwargs["shuffle_calibration_samples"] = False
    if "concatenate_data" in oneshot_sig.parameters:
        oneshot_kwargs["concatenate_data"] = False

    model = oneshot(**oneshot_kwargs) or model
    if use_cuda:
        torch.cuda.synchronize(device)
    quant_seconds = round(time.perf_counter() - t_quant0, 3)

    peak_alloc = round(torch.cuda.max_memory_allocated(device) / 2**20, 1) if use_cuda else None
    peak_resv = round(torch.cuda.max_memory_reserved(device) / 2**20, 1) if use_cuda else None

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    save_sig = inspect.signature(model.save_pretrained)
    if "save_compressed" in save_sig.parameters:
        model.save_pretrained(str(ckpt_dir), save_compressed=True)
    else:
        model.save_pretrained(str(ckpt_dir))
    tokenizer.save_pretrained(str(ckpt_dir))

    size_mb = round(directory_size_bytes(ckpt_dir) / 2**20, 2)
    ckpt_hashes = checkpoint_file_hashes(ckpt_dir)

    del model
    if use_cuda:
        torch.cuda.empty_cache()

    reload_report: dict[str, Any] | None = None
    if verify_reload:
        reload_report = verify_reload_and_infer(
            ckpt_dir,
            model_id=cfg["model_id"],
            model_revision=cfg["model_revision"],
            device=device,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )

    gpu_name = torch.cuda.get_device_name(device) if use_cuda else "CPU"
    gpu_total_mb = round(torch.cuda.get_device_properties(device).total_memory / 2**20, 1) if use_cuda else None

    base_meta.update(
        status="complete",
        finished_at_utc=datetime.now(timezone.utc).isoformat(),
        gpu=gpu_name,
        gpu_vram_total_mb=gpu_total_mb,
        resolved_commit=resolved_commit,
        recipe=recipe_meta,
        load_seconds=load_seconds,
        quantization_seconds=quant_seconds,
        peak_vram_allocated_mb=peak_alloc,
        peak_vram_reserved_mb=peak_resv,
        checkpoint_dir=str(ckpt_dir),
        checkpoint_size_mb=size_mb,
        checkpoint_files_sha256=ckpt_hashes,
        reload_verification=reload_report,
    )
    write_json(meta_path, base_meta)
    return base_meta
