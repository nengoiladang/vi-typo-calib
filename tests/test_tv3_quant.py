"""CPU-only unit tests for TV3 manifest adapter, dry-run quantization, batch resume, and bundle."""

from __future__ import annotations

import ast
import copy
import json
import tempfile
import unittest
from pathlib import Path

from unittest import mock

from quant.awq_runner import build_awq_recipe
from quant.batch_runner import estimate_gpu_budget, run_batch
from quant.cli import main as quant_main
from quant.manifest_adapter import (
    build_padded_batch,
    load_and_validate_manifest,
    load_quant_config,
)
from vi_typo_calib.data import digest, write_json

REPO_ROOT = Path(__file__).resolve().parents[1]
SMOKE_SELECTIONS = REPO_ROOT / "examples" / "smoke_results" / "selections"


def _make_manifest(
    *,
    method: str = "mixed_sensitive",
    seed: int = 17,
    synthetic_run: bool = False,
    trial_run: bool = False,
    token_budget: int = 65536,
    revision: str = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
) -> dict:
    """Build a valid canonical manifest matching TV1's schema."""
    half = token_budget // 2
    quarter = token_budget // 4
    entries = []
    if method == "clean_random":
        specs = [("clean", token_budget)]
    else:
        specs = [("clean", half), ("strip_diacritics", quarter), ("swap_adjacent", quarter)]

    idx = 0
    for variant, target_tokens in specs:
        remaining = target_tokens
        while remaining > 0:
            idx += 1
            seq_len = min(512, remaining)
            if seq_len < 2 and entries:
                raise ValueError("Use token_budget >= 8 in helper")
            token_ids = list(range(10, 10 + seq_len))
            entries.append({
                "id": f"item-{idx}",
                "document_id": f"doc-{idx}",
                "source": "viwiki",
                "stratum": "viwiki",
                "variant": variant,
                "candidate_sha256": digest({"id": f"item-{idx}"}),
                "score": 0.12 if variant != "clean" else None,
                "prefix_tokens": seq_len - 1,
                "original_tokens": seq_len,
                "useful_tokens": seq_len,
                "continuation_tokens_kept": 1,
                "token_ids": token_ids,
            })
            remaining -= seq_len

    totals = (
        {"clean": token_budget, "strip_diacritics": 0, "swap_adjacent": 0}
        if method == "clean_random"
        else {"clean": half, "strip_diacritics": quarter, "swap_adjacent": quarter}
    )
    manifest = {
        "schema_version": 1,
        "method": method,
        "seed": seed,
        "synthetic_run": synthetic_run,
        "trial_run": trial_run,
        "score_run_id": "run-test",
        "scores_sha256": "abc",
        "model": {
            "model_id": "Qwen/Qwen2.5-1.5B-Instruct",
            "revision": revision,
            "tokenizer_revision": revision,
        },
        "protocol_version": "tv1-week1-v1",
        "max_sequence_tokens": 512,
        "token_budget": token_budget,
        "token_totals": totals,
        "entries": entries,
    }
    manifest["manifest_sha256"] = digest(manifest)
    return manifest


class TV3QuantTests(unittest.TestCase):
    def test_config_matches_pinned_protocol(self):
        cfg = load_quant_config()
        self.assertEqual(cfg["model_id"], "Qwen/Qwen2.5-1.5B-Instruct")
        self.assertEqual(cfg["model_revision"], "989aa7980e4cf806f80c7fef2b1adb7bc71aa306")
        self.assertEqual(cfg["dtype"], "bfloat16")
        self.assertEqual(cfg["attn_implementation"], "sdpa")
        self.assertEqual(cfg["expected_token_budget"], 65536)
        self.assertEqual(cfg["max_sequence_tokens"], 512)

    def test_production_manifest_preserves_exact_token_ids(self):
        cfg = load_quant_config()
        manifest = _make_manifest(method="mixed_sensitive", seed=17, token_budget=65536)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mixed_sensitive.seed-17.json"
            write_json(path, manifest)
            loaded, records = load_and_validate_manifest(path, cfg)
            self.assertEqual(loaded["manifest_sha256"], manifest["manifest_sha256"])
            self.assertEqual(sum(r["useful_tokens"] for r in records), 65536)
            for entry, rec in zip(manifest["entries"], records):
                self.assertEqual(rec["input_ids"], entry["token_ids"])
                self.assertEqual(rec["attention_mask"], [1] * len(entry["token_ids"]))

    def test_rejects_synthetic_trial_tampered_or_oversized_manifests(self):
        cfg = load_quant_config()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # Synthetic manifest rejected unless allow_synthetic=True
            syn_path = SMOKE_SELECTIONS / "clean_random.seed-17.json"
            with self.assertRaisesRegex(ValueError, "synthetic_run=true"):
                load_and_validate_manifest(syn_path, cfg)
            _, syn_recs = load_and_validate_manifest(syn_path, cfg, allow_synthetic=True, limit_sequences=8)
            self.assertEqual(len(syn_recs), 8)

            # Trial manifest rejected unless allow_trial=True
            trial_m = _make_manifest(trial_run=True, token_budget=1024)
            trial_path = root / "trial.json"
            write_json(trial_path, trial_m)
            with self.assertRaisesRegex(ValueError, "trial_run=true"):
                load_and_validate_manifest(trial_path, cfg)
            _, trial_recs = load_and_validate_manifest(trial_path, cfg, allow_trial=True)
            self.assertEqual(sum(r["useful_tokens"] for r in trial_recs), 1024)

            # Tampered SHA-256 rejected
            tampered = copy.deepcopy(_make_manifest(token_budget=65536))
            tampered["entries"][0]["token_ids"][0] += 1
            tampered_path = root / "tampered.json"
            write_json(tampered_path, tampered)
            with self.assertRaisesRegex(ValueError, "manifest_sha256 mismatch"):
                load_and_validate_manifest(tampered_path, cfg)

            # Wrong budget rejected
            short_m = _make_manifest(token_budget=2048)
            short_path = root / "short.json"
            write_json(short_path, short_m)
            with self.assertRaisesRegex(ValueError, "token_budget"):
                load_and_validate_manifest(short_path, cfg)

    def test_padded_batch_masks_only_padding_tokens(self):
        records = [
            {"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1]},
            {"input_ids": [4, 5], "attention_mask": [1, 1]},
        ]
        right = build_padded_batch(records, pad_token_id=99, padding_side="right")
        self.assertEqual(right["input_ids"], [[1, 2, 3], [4, 5, 99]])
        self.assertEqual(right["attention_mask"], [[1, 1, 1], [1, 1, 0]])

        left = build_padded_batch(records, pad_token_id=99, padding_side="left")
        self.assertEqual(left["input_ids"], [[1, 2, 3], [99, 4, 5]])
        self.assertEqual(left["attention_mask"], [[1, 1, 1], [0, 1, 1]])

    def test_dry_run_cli_and_batch_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dry_out = root / "dry_single"
            quant_main([
                "quantize",
                "--manifest", str(SMOKE_SELECTIONS / "clean_random.seed-17.json"),
                "--output", str(dry_out),
                "--allow-synthetic",
                "--limit", "6",
                "--dry-run",
            ])
            meta = json.loads((dry_out / "run_meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["status"], "dry_run")
            self.assertEqual(meta["selected_sequences"], 6)

            manifests_dir = root / "manifests"
            manifests_dir.mkdir()
            for method in ("clean_random", "mixed_random", "mixed_sensitive"):
                for seed in (17, 42):
                    write_json(
                        manifests_dir / f"{method}.seed-{seed}.json",
                        _make_manifest(method=method, seed=seed, token_budget=65536),
                    )

            batch_out = root / "batch"
            first = run_batch(manifests_dir, batch_out, seeds=[17], dry_run=True)
            self.assertEqual(first["completed_runs"], 3)
            self.assertEqual(first["status"], "dry_run")

            # Resume adds seed 42 without overwriting seed 17 runs
            second = run_batch(manifests_dir, batch_out, seeds=[17, 42], resume=True, dry_run=True)
            self.assertEqual(second["completed_runs"], 6)
            self.assertEqual([r["run_name"] for r in second["runs"]], [
                "clean_random.seed-17", "mixed_random.seed-17", "mixed_sensitive.seed-17",
                "clean_random.seed-42", "mixed_random.seed-42", "mixed_sensitive.seed-42",
            ])

    def test_gpu_budget_estimator(self):
        est = estimate_gpu_budget(
            trial_quant_seconds=20.0,
            trial_sequences=16,
            target_tokens=65536,
            avg_tokens_per_seq=350.0,
            n_quant_runs=9,
            eval_minutes_total=45.0,
            reserve_fraction=0.25,
        )
        self.assertGreater(est["recommended_gpu_hours_with_reserve"], est["estimated_quant_total_hours_9_runs"])
        self.assertEqual(est["reserve_fraction"], 0.25)

    def test_pydantic_awq_modifier_fields_detected(self):
        class FakePydanticAWQ:
            model_fields = {"scheme": None, "targets": None, "ignore": None, "duo_scaling": None}

            def __init__(self, **data):
                self.data = data
                self.scheme = data.get("scheme")

        cfg = load_quant_config()["quantization"]
        with mock.patch("quant.awq_runner._import_awq_modifier", return_value=(FakePydanticAWQ, "fake.awq")):
            recipe, desc = build_awq_recipe(cfg)
        self.assertEqual(len(recipe), 1)
        self.assertEqual(recipe[0].data["scheme"], "W4A16")
        self.assertEqual(recipe[0].data["ignore"], ["lm_head"])
        self.assertEqual(desc["modifiers"][0]["kwargs"]["duo_scaling"], "both")

    def test_kaggle_notebook_valid_syntax(self):
        nb_path = REPO_ROOT / "notebooks" / "tv3_week1_kaggle.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertGreaterEqual(len(code_cells), 6)
        for cell in code_cells:
            source = "".join(cell["source"])
            ast.parse(source)


if __name__ == "__main__":
    unittest.main()
