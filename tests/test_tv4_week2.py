"""Unit and integration tests for TV4 Week 2 deliverables:
  - Paired passage-cluster bootstrap (stats_bootstrap.py)
  - 30-run quality matrix, partial checkpoint reload verification, Day-14 gate (week2_quality.py)
  - Trial figure generation and log provenance (plot_results.py)
  - Batch runner & Kaggle Week 2 notebook syntax (eval_week2_batch.py, tv4_week2_kaggle.ipynb)
"""

from __future__ import annotations

import ast
import csv
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from eval.src import plot_results, stats_bootstrap, week2_quality
from eval.src.data_belebele import CONDITIONS, load_split, load_tv2_dir
from eval.src.prompt import LABELS, compute_prompt_hash, load_config
from eval.src.run_eval import run_key
from vi_typo_calib.data import digest, file_digest, write_json

ROOT = Path(__file__).resolve().parents[1]
TV2 = ROOT / "data" / "tv2"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _write_synthetic_run(
    out_dir: Path,
    *,
    items: list[dict],
    cfg: dict,
    parquet_sha: str,
    config_id: str,
    seed: int,
    condition: str,
    split: str = "dev",
    smoke: bool = False,
    trial_run: bool = False,
    quant_run_id: str | None = None,
    rng_seed: int = 0,
    passage_bias: float = 0.0,
) -> tuple[Path, Path]:
    """Create a deterministic, checksum-valid per-item evaluation artifact for testing."""
    phash = compute_prompt_hash(cfg)
    rng = np.random.default_rng(rng_seed)
    # Optional passage-level correlation so cluster variance > item-level variance
    pids = sorted({it["passage_id"] for it in items})
    p_offset = {pid: float(rng.normal(0.0, passage_bias)) for pid in pids}

    rows = []
    for it in items:
        ans_idx = LABELS.index(it["answer"])
        logits = rng.normal(-2.0, 0.7, size=4)
        logits[ans_idx] += 0.9 + p_offset[it["passage_id"]]
        # Normalize to valid log-probabilities
        m = float(np.max(logits))
        lse = m + math.log(sum(math.exp(float(v) - m) for v in logits))
        lps = [float(v) - lse for v in logits]
        pred = LABELS[int(np.argmax(lps))]
        rows.append({
            "item_id": it["item_id"],
            "passage_id": it["passage_id"],
            "split": split,
            "config_id": config_id,
            "seed": seed,
            "condition": condition,
            "logp_A": lps[0],
            "logp_B": lps[1],
            "logp_C": lps[2],
            "logp_D": lps[3],
            "pred": pred,
            "answer": it["answer"],
            "correct": bool(pred == it["answer"]),
            "question_variant_hash": it["question_variant_hash"],
            "prompt_hash": phash,
            "n_prompt_tokens": 210,
            "truncated": False,
        })

    out_dir.mkdir(parents=True, exist_ok=True)
    key = run_key(config_id, seed, condition, split, smoke=smoke)
    jpath = out_dir / f"{key}.jsonl"
    cpath = out_dir / f"{key}.csv"
    mpath = out_dir / f"{key}.meta.json"

    jpath.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False, allow_nan=False) for r in rows) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    pd.DataFrame(rows).to_csv(cpath, index=False, encoding="utf-8-sig")

    q_id = None if config_id == "fp16" else (quant_run_id or digest([config_id, seed]))
    meta = {
        "protocol_version": cfg["protocol_version"],
        "config_id": config_id,
        "seed": seed,
        "condition": condition,
        "split": split,
        "prompt_hash": phash,
        "data_sha256": parquet_sha,
        "item_ids_sha256": digest([i["item_id"] for i in items]),
        "checkpoint_path": "Qwen/Qwen2.5-1.5B-Instruct" if config_id == "fp16" else f"/quant/{config_id}.seed-{seed}",
        "model_revision": cfg["model"]["revision"],
        "synthetic_run": smoke,
        "tv2_data_status": "frozen",
        "split_status": "official_tv2_frozen",
        "trial_run": trial_run,
        "quant_run_id": q_id,
        "calibration_seed": None if config_id == "fp16" else seed,
        "checkpoint_files_sha256": None if config_id == "fp16" else {"model.safetensors": q_id},
        "dtype": "float16",
        "padding_side": "left",
        "batch_size": 8,
        "status": "complete",
        "n_items": len(rows),
        "n_truncated": 0,
        "accuracy": sum(r["correct"] for r in rows) / len(rows),
        "elapsed_seconds": 10.5,
        "peak_vram_allocated_mb": 3100.0 if config_id == "fp16" else 1450.0,
        "jsonl_sha256": file_digest(jpath),
        "csv_sha256": file_digest(cpath),
    }
    write_json(mpath, meta)
    return jpath, mpath


class ClusterBootstrapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        base = Path(cls.tmp.name)
        df, summary = load_tv2_dir(TV2)
        cls.parquet = base / "belebele_vie.parquet"
        df.to_parquet(cls.parquet, index=False)
        (base / "split_summary.json").write_text(json.dumps(summary), encoding="utf-8")
        cls.cfg = load_config()
        cls.cfg_path = base / "eval.yaml"
        cls.cfg_path.write_text(yaml.safe_dump(cls.cfg, allow_unicode=True), encoding="utf-8")
        cls.pq_sha = file_digest(cls.parquet)
        cls.items_by_cond = {c: load_split(cls.parquet, "dev", c) for c in CONDITIONS}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_vectorized_cluster_bootstrap_matches_bruteforce_passage_resampling(self):
        with tempfile.TemporaryDirectory() as t:
            rdir = Path(t) / "per_item"
            items = self.items_by_cond["clean"]
            _write_synthetic_run(rdir, items=items, cfg=self.cfg, parquet_sha=self.pq_sha,
                                 config_id="fp16", seed=0, condition="clean", rng_seed=11)
            for cond in ("strip_diacritics", "swap_adjacent"):
                _write_synthetic_run(rdir, items=self.items_by_cond[cond], cfg=self.cfg, parquet_sha=self.pq_sha,
                                     config_id="fp16", seed=0, condition=cond, rng_seed=12)
            _write_synthetic_run(rdir, items=items, cfg=self.cfg, parquet_sha=self.pq_sha,
                                 config_id="mixed_random", seed=17, condition="clean", rng_seed=21)
            _write_synthetic_run(rdir, items=items, cfg=self.cfg, parquet_sha=self.pq_sha,
                                 config_id="mixed_sensitive", seed=17, condition="clean", rng_seed=31)

            rep = stats_bootstrap.run_bootstrap_analysis(
                rdir, self.parquet, self.cfg, split="dev", n_boot=250, boot_seed=2026, seeds=[17]
            )
            rq3 = next(
                c for c in rep["per_condition_all"]["contrasts"]
                if c["condition"] == "clean" and c["contrast_id"] == "RQ3_primary"
            )

            # Brute-force reference: explicitly resample passage lists and gather item rows
            df_mr = pd.DataFrame([json.loads(l) for l in (rdir / "mixed_random__seed-17__clean__dev.jsonl").read_text(encoding="utf-8").splitlines()])
            df_ms = pd.DataFrame([json.loads(l) for l in (rdir / "mixed_sensitive__seed-17__clean__dev.jsonl").read_text(encoding="utf-8").splitlines()])
            pids = sorted(df_mr["passage_id"].unique())
            mr_by_p = {p: df_mr.loc[df_mr["passage_id"] == p, "correct"].tolist() for p in pids}
            ms_by_p = {p: df_ms.loc[df_ms["passage_id"] == p, "correct"].tolist() for p in pids}

            rng = np.random.default_rng(2026)
            draws = rng.integers(0, len(pids), size=(250, len(pids)))
            brute_deltas = []
            for b in range(250):
                mr_items, ms_items = [], []
                for idx in draws[b]:
                    p = pids[int(idx)]
                    mr_items.extend(mr_by_p[p])
                    ms_items.extend(ms_by_p[p])
                brute_deltas.append(sum(ms_items) / len(ms_items) - sum(mr_items) / len(mr_items))

            lo, hi = np.quantile(brute_deltas, [0.025, 0.975]).tolist()
            self.assertAlmostEqual(rq3["boot_mean"], float(np.mean(brute_deltas)), places=12)
            self.assertAlmostEqual(rq3["ci95_low"], float(lo), places=12)
            self.assertAlmostEqual(rq3["ci95_high"], float(hi), places=12)

    def test_identical_runs_have_zero_contrast_and_cluster_se_exceeds_iid_under_correlation(self):
        with tempfile.TemporaryDirectory() as t:
            rdir = Path(t) / "per_item"
            items = self.items_by_cond["clean"]
            # Two identical methods (same rng_seed=77) + strong passage correlation (passage_bias=3.0)
            _write_synthetic_run(rdir, items=items, cfg=self.cfg, parquet_sha=self.pq_sha,
                                 config_id="mixed_random", seed=17, condition="clean", rng_seed=77, passage_bias=3.0)
            _write_synthetic_run(rdir, items=items, cfg=self.cfg, parquet_sha=self.pq_sha,
                                 config_id="mixed_sensitive", seed=17, condition="clean", rng_seed=77, passage_bias=3.0)
            _write_synthetic_run(rdir, items=items, cfg=self.cfg, parquet_sha=self.pq_sha,
                                 config_id="fp16", seed=0, condition="clean", rng_seed=1)

            rep = stats_bootstrap.run_bootstrap_analysis(
                rdir, self.parquet, self.cfg, split="dev", n_boot=2000, boot_seed=2026, seeds=[17]
            )
            rq3 = next(c for c in rep["per_condition_all"]["contrasts"] if c["contrast_id"] == "RQ3_primary")
            self.assertEqual(rq3["point"], 0.0)
            self.assertEqual(rq3["ci95_low"], 0.0)
            self.assertEqual(rq3["ci95_high"], 0.0)

            # Cluster bootstrap CI width on correlated passages is wider than naive i.i.d. binomial SE
            desc_mr = next(d for d in rep["per_condition_all"]["descriptive"] if d["method"] == "mixed_random")
            p = desc_mr["mean_accuracy"]
            iid_se = math.sqrt(p * (1.0 - p) / desc_mr["n_items"])
            cluster_half_width = (desc_mr["ci95_high"] - desc_mr["ci95_low"]) / (2.0 * 1.96)
            self.assertGreater(cluster_half_width, iid_se * 1.15)

    def test_test_split_and_trial_runs_are_guarded(self):
        with tempfile.TemporaryDirectory() as t:
            rdir = Path(t) / "per_item"
            _write_synthetic_run(rdir, items=self.items_by_cond["clean"], cfg=self.cfg, parquet_sha=self.pq_sha,
                                 config_id="clean_random", seed=17, condition="clean", trial_run=True, rng_seed=5)
            with self.assertRaises(PermissionError):
                stats_bootstrap.run_bootstrap_analysis(rdir, self.parquet, self.cfg, split="test")
            with self.assertRaises(ValueError):
                stats_bootstrap.run_bootstrap_analysis(rdir, self.parquet, self.cfg, split="dev")


class FullMatrixQualityReloadAndPlotTests(unittest.TestCase):
    def test_30_run_matrix_reload_verification_day14_gate_and_figures(self):
        with tempfile.TemporaryDirectory() as t:
            base = Path(t)
            df, summary = load_tv2_dir(TV2)
            parquet = base / "belebele_vie.parquet"
            df.to_parquet(parquet, index=False)
            pq_sha = file_digest(parquet)
            cfg = load_config()
            cfg_path = base / "eval.yaml"
            cfg_path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
            items_by_cond = {c: load_split(parquet, "dev", c) for c in CONDITIONS}

            rdir = base / "per_item"
            reload_dir = base / "reload_check"
            counter = 1
            for cond in CONDITIONS:
                _write_synthetic_run(rdir, items=items_by_cond[cond], cfg=cfg, parquet_sha=pq_sha,
                                     config_id="fp16", seed=0, condition=cond, rng_seed=counter)
                counter += 1
            for seed in (17, 42, 2026):
                for method in ("clean_random", "mixed_random", "mixed_sensitive"):
                    q_id = digest(["prod-awq", method, seed])
                    for cond in CONDITIONS:
                        _write_synthetic_run(
                            rdir, items=items_by_cond[cond], cfg=cfg, parquet_sha=pq_sha,
                            config_id=method, seed=seed, condition=cond, quant_run_id=q_id, rng_seed=counter,
                        )
                        counter += 1

            # Partial reload run (first 50 items copied verbatim from mixed_sensitive seed 17 clean)
            src_key = run_key("mixed_sensitive", 17, "clean", "dev")
            full_rows = [json.loads(l) for l in (rdir / f"{src_key}.jsonl").read_text(encoding="utf-8").splitlines()][:50]
            reload_dir.mkdir(parents=True, exist_ok=True)
            rj = reload_dir / f"{src_key}.jsonl"
            rc = reload_dir / f"{src_key}.csv"
            rm = reload_dir / f"{src_key}.meta.json"
            rj.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in full_rows) + "\n", encoding="utf-8", newline="\n")
            pd.DataFrame(full_rows).to_csv(rc, index=False, encoding="utf-8-sig")
            fmeta = json.loads((rdir / f"{src_key}.meta.json").read_text(encoding="utf-8"))
            fmeta.update(n_items=50, jsonl_sha256=file_digest(rj), csv_sha256=file_digest(rc))
            write_json(rm, fmeta)

            qrep = week2_quality.build_quality_report(
                rdir, parquet, cfg, split="dev", stage="full", reload_dir=reload_dir, min_reload_items=20
            )
            self.assertEqual(qrep["expected_runs"], 30)
            self.assertEqual(qrep["valid_runs"], 30)
            self.assertTrue(qrep["all_runs_valid"])
            self.assertEqual(qrep["distinct_quant_checkpoints"], 9)
            self.assertTrue(qrep["reload_verification"]["all_ok"])

            # Day 14 gate stays False while TV2 is still pending_independent_review
            qa_dir = base / "qa"
            qa_dir.mkdir()
            label_csv = qa_dir / "label_check_20.csv"
            with label_csv.open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["item_id", "kết luận người kiểm (đúng/sai)", "ghi chú"])
                w.writeheader()
                for i in range(20):
                    w.writerow({"item_id": f"id-{i}", "kết luận người kiểm (đúng/sai)": "đúng", "ghi chú": ""})
            adj_md = qa_dir / "label_adjudication.md"
            adj_md.write_text("ok\n", encoding="utf-8")

            gate_pending = week2_quality.evaluate_day14_gate(
                qrep, cfg=cfg, tv2_dir=TV2, results_dir=rdir, label_check_csv=label_csv, adjudication_md=adj_md
            )
            self.assertFalse(gate_pending["gate_passed"])
            self.assertFalse(gate_pending["gates"][0]["ok"])  # TV2 not frozen yet

            # Real repo label_check_20.csv + adjudication.json passes Gate 2 with checksum_ok=True
            gate_real_label = week2_quality.evaluate_day14_gate(
                qrep,
                cfg=cfg,
                tv2_dir=TV2,
                results_dir=rdir,
                label_check_csv=ROOT / "eval" / "qa" / "label_check_20.csv",
                adjudication_md=ROOT / "eval" / "qa" / "label_adjudication.md",
            )
            self.assertTrue(gate_real_label["gates"][1]["ok"])
            self.assertIn("checksum_ok=True", gate_real_label["gates"][1]["detail"])

            # Flip a reloaded prediction -> reload verification must fail
            tampered = list(full_rows)
            tampered[0] = dict(tampered[0], pred=next(l for l in LABELS if l != tampered[0]["pred"]))
            rj.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in tampered) + "\n", encoding="utf-8", newline="\n")
            bad_reload = week2_quality.verify_reload_runs(rdir, reload_dir, split="dev")
            self.assertFalse(bad_reload["all_ok"])

            # Bootstrap + 3 trial figures on the full 30-run matrix
            stats_dir = base / "stats"
            fig_dir = base / "figs"
            boot = stats_bootstrap.main([
                "--config", str(cfg_path),
                "--dataset", str(parquet),
                "--results-dir", str(rdir),
                "--split", "dev",
                "--n-boot", "500",
                "--out-dir", str(stats_dir),
            ])
            self.assertTrue(boot["matrix_complete"])
            self.assertEqual(boot["n_runs_loaded"], 30)
            self.assertEqual(len(boot["per_condition_all"]["descriptive"]), 12)  # 4 methods x 3 conditions

            fman = plot_results.generate_figures(
                stats_dir / "bootstrap__dev.json",
                bench_dir=ROOT / "eval" / "results" / "bench",
                results_dir=rdir,
                out_dir=fig_dir,
            )
            self.assertEqual(len(fman["figures"]), 3)
            for finfo in fman["figures"].values():
                raw_p = Path(finfo["path"])
                fpath = raw_p if raw_p.is_absolute() else (ROOT / raw_p)
                self.assertTrue(fpath.is_file())
                self.assertEqual(fpath.read_bytes()[:8], PNG_MAGIC)
                self.assertEqual(file_digest(fpath), finfo["sha256"])

    def test_historical_prefilter_fp16_subset_matches_reviewed_dev_counts(self):
        cfg = load_config()
        legacy_dir = ROOT / "eval" / "results" / "per_item"
        active_pq = ROOT / "eval" / "data" / "belebele_vie.parquet"
        with self.assertRaises(ValueError):
            stats_bootstrap.run_bootstrap_analysis(legacy_dir, active_pq, cfg, split="dev", strict_data_sha=True)

        rep = stats_bootstrap.run_bootstrap_analysis(
            legacy_dir, active_pq, cfg, split="dev", n_boot=500, boot_seed=2026, strict_data_sha=False
        )
        self.assertTrue(rep["historical_subset_filtered"])
        self.assertEqual(rep["common_3condition_items"], 177)
        by_cond = {d["condition"]: d for d in rep["per_condition_all"]["descriptive"] if d["method"] == "fp16"}
        self.assertEqual(by_cond["clean"]["n_items"], 179)
        self.assertEqual(by_cond["strip_diacritics"]["n_items"], 179)
        self.assertEqual(by_cond["swap_adjacent"]["n_items"], 177)
        self.assertAlmostEqual(by_cond["clean"]["mean_accuracy"], 129 / 179, places=12)
        self.assertAlmostEqual(by_cond["strip_diacritics"]["mean_accuracy"], 124 / 179, places=12)
        self.assertAlmostEqual(by_cond["swap_adjacent"]["mean_accuracy"], 129 / 177, places=12)

    def test_week2_notebook_valid_syntax(self):
        nb_path = ROOT / "eval" / "notebooks" / "tv4_week2_kaggle.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
        self.assertGreaterEqual(len(code_cells), 5)
        for cell in code_cells:
            src = "".join(line for line in cell["source"] if not line.lstrip().startswith("!"))
            ast.parse(src)


if __name__ == "__main__":
    unittest.main()
