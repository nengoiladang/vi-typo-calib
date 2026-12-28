"""Pre-authorization checks. No test predictions, network calls or GPU required."""
import ast
import json
import shutil
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import pandas as pd

from eval.scripts import tv4_week3 as runner
from eval.scripts.build_tv4_bundle import build_week3_bundle
from eval.src import behavioral, plot_results, stats_bootstrap, week3
from eval.src.prompt import LABELS, compute_prompt_hash, load_config
from eval.src.run_eval import run_key
from eval.src.smoke_backend import make_smoke_backend
from vi_typo_calib.data import file_digest, write_json

ROOT, CURRENT = week3.ROOT, week3.CURRENT
DEV = CURRENT / "per_item"
POLICY = week3.read(week3.POLICY)


class Week3LockTests(unittest.TestCase):
    def test_all_test_commands_stop_before_output_or_model(self):
        with tempfile.TemporaryDirectory() as t, patch.object(runner, "production") as run:
            for cmd in [["score", "--seed", "17"], ["replay"], ["report"]]:
                for options in ([], ["--allow_test"]):
                    with self.assertRaises(PermissionError):
                        runner.main([*cmd, *options, "--output", t])
            self.assertEqual(list(Path(t).iterdir()), [])
            run.assert_not_called()

    def test_no_single_flag_can_open_test(self):
        for team, active, enabled, flag in [(False, True, True, True), (True, False, True, True),
                                            (True, True, False, True), (True, True, True, False)]:
            cfg = load_config()
            cfg["evaluation"].update(active_split="test" if active else "dev", allow_test_eval=enabled)
            with patch.object(week3, "read", return_value=dict(POLICY, test_authorized=team)), \
                    patch.object(week3, "verify_inputs") as verify:
                with self.assertRaises(PermissionError):
                    week3.preflight(cfg, "test", flag)
                verify.assert_not_called()
        with self.assertRaises(ValueError):
            runner.main(["dev", "--allow_test"])
        with self.assertRaises(PermissionError):
            stats_bootstrap.main(["--split", "test", "--allow_test"])

    def test_changes_to_day14_rules_are_rejected(self):
        cfg = load_config()
        cfg["benchmark"]["num_runs"] = 1
        with self.assertRaises(ValueError):
            week3.preflight(cfg)
        cfg = load_config()
        cfg["scoring"]["batch_size"] = 1
        with self.assertRaises(ValueError):
            week3.preflight(cfg)

    def test_expected_budget(self):
        self.assertEqual([len(week3.models(s)) for s in week3.SEEDS], [4, 3, 3])
        seen = []
        for s in week3.SEEDS:
            seen.extend(week3.models(s))
        self.assertEqual(len(set(seen)), 10)
        self.assertEqual(seen.count(("fp16", 0)), 1)
        self.assertEqual(week3.stages(42), [17, 42])
        spec = week3.read(ROOT / "eval/results/diagnostics/day14_gate.json")["frozen_protocol_spec"]
        self.assertEqual(sum(spec["active_counts"]["test"].values()) * len(seen), 21230)


class BehavioralTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config()
        cls.items = behavioral.load_groups(POLICY)
        cls.phash = compute_prompt_hash(cls.cfg)
        cls.oracle = []
        for item in cls.items:
            row = {k: item[k] for k in ("item_id", "passage_id", "condition", "answer", "split",
                                       "question_variant_hash")}
            row.update(config_id="fp16", seed=0, prompt_hash=cls.phash, truncated=False)
            cls.choose(row, item["answer"])
            cls.oracle.append(row)

    @staticmethod
    def choose(row, label):
        row.update(pred=label, correct=label == row["answer"])
        row.update({f"logp_{k}": -1. if k == label else -10. for k in LABELS})

    def totals(self, rows):
        return [x["both_correct"] for x in behavioral.summarize(rows, self.items, "fp16", 0, self.phash)]

    def test_joint_correctness_including_stable_wrong_and_wrong_direction(self):
        self.assertEqual(self.totals(self.oracle), [20, 20, 20])
        rows = deepcopy(self.oracle)
        group = [r for r in rows if r["passage_id"] == rows[0]["passage_id"]]
        for r in group:
            if r["condition"] in ("clean", "strip_diacritics"):
                self.choose(r, next(k for k in LABELS if k != r["answer"]))
        self.assertEqual(self.totals(rows[::-1]), [19, 19, 19])
        rows = deepcopy(self.oracle)
        directional = next(r for r in rows if r["condition"] == "directional")
        clean = next(r for r in rows if r["passage_id"] == directional["passage_id"] and r["condition"] == "clean")
        self.choose(directional, next(k for k in LABELS if k not in (clean["answer"], directional["answer"])))
        self.assertEqual(self.totals(rows), [20, 20, 19])

    def test_reject_tampering_missing_duplicate_and_nonfinite(self):
        with self.assertRaises(ValueError):
            behavioral.load_groups(dict(POLICY, behavioral=dict(POLICY["behavioral"], include_in_G=True)))
        for change in (dict(truncated=True), dict(logp_C=float("nan")), dict(split="dev"),
                       dict(prompt_hash="bad"), dict(seed=17), dict(condition="unknown")):
            rows = [dict(self.oracle[0], **change), *self.oracle[1:]]
            with self.assertRaises(ValueError):
                self.totals(rows)
        for rows in (self.oracle[1:], [self.oracle[4], *self.oracle[1:]]):
            with self.assertRaises(ValueError):
                self.totals(rows)

    def test_cpu_smoke_all_80_inputs(self):
        tok, model, _ = make_smoke_backend(self.items, self.cfg)
        rows = behavioral.predict(self.items, model, tok, self.cfg, "fp16", 0, "cpu")
        self.assertEqual(len(rows), 80)
        self.assertEqual(len(self.totals(rows)), 3)
        self.assertTrue(all(r["split"] == "behavioral" for r in rows))


@unittest.skipUnless((CURRENT / "review.json").is_file(), "Full reviewed DEV evidence required")
class Week3HandoffTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config()
        _, cls.spec, cls.refs = week3.preflight(cls.cfg)

    def test_dev_rehearsal_matches_tv2_and_frozen_bootstrap(self):
        with tempfile.TemporaryDirectory() as t:
            report = runner.main(["dev", "--output", t])
            self.assertEqual((report["runs"], report["predictions"], report["pairs"]), (30, 5290, 3520))
            self.assertEqual(report["bootstrap"]["n_boot"], 5000)
            self.assertAlmostEqual(report["G"]["point"], 0.001872477804681157)
            self.assertEqual(len(list(Path(t).rglob("*.png"))), 3)
            self.assertFalse(list(Path(t).rglob("*__test*")))

    def test_staged_matrix_and_missing_run(self):
        with tempfile.TemporaryDirectory() as t:
            folder = Path(t)
            for seed, n in [(17, 12), (42, 21)]:
                for method, s in week3.models(seed):
                    for path in DEV.glob(f"{method}__seed-{s}__*"):
                        shutil.copyfile(path, folder / path.name)
                result = week3.validate_matrix(folder, self.cfg, self.spec, self.refs, "dev", seed)
                self.assertEqual(result["runs"], n)
                rep = stats_bootstrap.run_bootstrap_analysis(folder, ROOT / self.cfg["data"]["parquet"],
                                                             self.cfg, seeds=week3.stages(seed), n_boot=100)
                self.assertIsNone(rep["paired"]["G"])
                self.assertTrue(rep["matrix_complete"])
            with self.assertRaisesRegex(ValueError, "Missing completed"):
                week3.validate_matrix(folder, self.cfg, self.spec, self.refs, "dev", 2026)
            with self.assertRaisesRegex(ValueError, "Unexpected runs"):
                week3.validate_matrix(folder, self.cfg, self.spec, self.refs, "dev", 17)

    def test_reject_wrong_checkpoint_backend_and_missing_weights(self):
        name = run_key(week3.S, 17, "clean", "dev") + ".meta.json"
        meta = week3.read(DEV / name)
        week3.verify_backend(meta, week3.S, 17, self.cfg, self.refs)
        for changed in (dict(trial_run=True), dict(tokenizer_vocab_sha256="changed"),
                        dict(quant_run_id="wrong"), dict(calibration_seed=42)):
            with self.assertRaises(ValueError):
                week3.verify_backend(dict(meta, **changed), week3.S, 17, self.cfg, self.refs)
        with self.assertRaises(FileNotFoundError):
            week3.checkpoints(CURRENT, [(week3.S, 17)], self.refs)

    def test_no_unverified_replay_or_partial_benchmark(self):
        with tempfile.TemporaryDirectory() as t:
            folder = Path(t)
            with self.assertRaises(ValueError):
                week3.verify_replay(DEV, folder, self.cfg, self.refs, self.spec["active_counts"]["dev"])
            with self.assertRaises(ValueError):
                week3.verify_bench(folder, self.cfg, self.refs)

    def test_transition_guards(self):
        frame = pd.read_csv(ROOT / "eval/results/stats/pairs__dev.csv", nrows=2)
        for bad in (frame.iloc[[0, 0]], frame.assign(tir=float("nan"))):
            with self.assertRaises(ValueError):
                week3.transitions(bad)

    def test_shared_tir_path_using_only_dev_fixtures(self):
        # Exercise the test-specific statistics branch without opening the held-out split.
        from scripts.tv1_week3 import question_features
        parquet = ROOT / self.cfg["data"]["parquet"]
        data = stats_bootstrap.discover_completed_runs(DEV, parquet, self.cfg, split="dev")
        counts, sha = question_features("dev", data[2])
        with patch.object(stats_bootstrap, "discover_completed_runs", return_value=data), \
                patch("scripts.tv1_week3.question_features", return_value=(counts, sha)) as tokenize:
            rep = stats_bootstrap.run_bootstrap_analysis(DEV, parquet, self.cfg, split="test", n_boot=100)
        tokenize.assert_called_once_with("test", data[2])
        expected = week3.read(ROOT / "eval/results/stats/bootstrap__dev.json")["paired"]
        for kind, section in rep["paired"]["by_error"].items():
            self.assertAlmostEqual(section["H1b_spearman"]["point"], expected["by_error"][kind]["H1b_spearman"]["point"])
        frame = week3.transitions(pd.read_csv(ROOT / "eval/results/stats/pairs__dev.csv"))
        frame.loc[frame.config_id == week3.S, "clean_correct"] += 1
        with self.assertRaisesRegex(ValueError, "reconcile"):
            week3.paired_effects(frame, rep["paired"], week3.SEEDS)

    def test_forced_benchmark_uses_same_prompts_and_checks_actual_token_count(self):
        items = week3.load_split(ROOT / self.cfg["data"]["parquet"], "dev", "clean", 20)
        ref = week3.read(DEV / (run_key(week3.S, 17, "clean", "dev") + ".meta.json"))
        with tempfile.TemporaryDirectory() as t:
            folder = Path(t)
            for method, seed in week3.AUX.values():
                meta = week3.read(DEV / (run_key(method, seed, "clean", "dev") + ".meta.json"))
                if method == week3.F:
                    meta.update(checkpoint_path=self.cfg["model"]["model_id"], **{
                        k: ref[k] for k in ("tokenizer_vocab_sha256", "chat_template_sha256")})
                forced = dict(min_new_tokens=64, max_new_tokens=64, peak_allocated_mb=2000,
                              runs=[dict(generated_tokens_total=1280, generated_tokens_min=64,
                                         generated_tokens_max=64, decode_tok_per_s=1., ttft_ms_mean=2.) for _ in range(3)])
                meta.update(num_prompts=20, item_ids=[i["item_id"] for i in items], gpu="fixture",
                            libraries={}, device="cuda:0", vram_after_load_mb=1000, warmup=3, num_runs=3,
                            modes=dict(forced=forced))
                path = folder / f"bench__{method}.json"
                write_json(path, meta)
            week3.verify_bench(folder, self.cfg, self.refs)
            # Also exercise Week 3 4-panel test cost figure on verified benchmarks (no test predictions needed).
            boot_dev = week3.read(ROOT / "eval/results/stats/bootstrap__dev.json")
            boot_path = folder / "bootstrap__test.json"
            write_json(boot_path, dict(boot_dev, split="test"))
            fig_manifest = plot_results.generate_figures(
                boot_path,
                bench_dir=folder,
                results_dir=DEV,
                out_dir=folder / "figs",
                tv1_score_run=CURRENT / "tv1_score_run.json",
                tv3_progress=CURRENT / "progress_manifest.json",
            )
            self.assertEqual(len(fig_manifest["figures"]), 3)
            for info in fig_manifest["figures"].values():
                self.assertEqual(Path(info["path"]).read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            forced["runs"][0]["generated_tokens_min"] = 63
            write_json(path, meta)
            with self.assertRaisesRegex(ValueError, "Invalid forced"):
                week3.verify_bench(folder, self.cfg, self.refs)

    def test_notebook_and_bundle(self):
        book = week3.read(ROOT / "eval/notebooks/tv4_week3_kaggle.ipynb")
        code = ["".join(c["source"]) for c in book["cells"] if c["cell_type"] == "code"]
        for source in code:
            ast.parse(source)
        self.assertIn('ACTION = "dev"', code[0])
        self.assertIn("ALLOW_TEST = False", code[0])
        with tempfile.TemporaryDirectory() as t:
            path = build_week3_bundle(Path(t) / "input.zip")
            with ZipFile(path) as z:
                hashes = json.loads(z.read("tv4-week3/input_manifest.json"))
                self.assertEqual(hashes["configs/day14_protocol.json"], file_digest(week3.POLICY))
                self.assertIn("eval/scripts/tv4_week3.py", hashes)
                self.assertIn("data/tv2/week2/behavioral_inputs.jsonl", hashes)
                self.assertFalse(any("__test" in name or name.endswith(".safetensors") for name in hashes))
                self.assertEqual(len([name for name in hashes if name.endswith("__dev.meta.json")]), 30)
                self.assertIsNone(z.testzip())


if __name__ == "__main__":
    unittest.main()
