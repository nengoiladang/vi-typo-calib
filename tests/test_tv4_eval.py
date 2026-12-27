"""TV4 tests. Real TV2 data (dev/test normalised in code, test text never displayed) + toy CPU model.

Toy-model numbers are SMOKE TESTS of the plumbing, never results.
"""

import copy
import csv
import json
import math
import tempfile
import unittest
from pathlib import Path

import torch
import yaml

from eval.src import batch_invariance, bench, qa_checks, run_eval
from eval.src.data_belebele import (CONDITIONS, export_label_check, load_split, load_tv2_dir, map_answer)
from eval.src.prompt import LABELS, compute_prompt_hash, encode_prompt, load_config, render_prompt
from eval.src.scoring import score_items, score_prompts
from eval.src.smoke_backend import make_smoke_backend
from vi_typo_calib.data import file_digest

ROOT = Path(__file__).resolve().parents[1]
TV2 = ROOT / "data" / "tv2"


def make_env(tmp: Path):
    """Parquet + summary + config copy (max_input_tokens raised: toy tokenizer is character level)."""
    df, summary = load_tv2_dir(TV2)
    parquet = tmp / "belebele_vie.parquet"
    df.to_parquet(parquet, index=False)
    summary["parquet_sha256"] = file_digest(parquet)
    (tmp / "split_summary.json").write_text(json.dumps(summary, ensure_ascii=False), encoding="utf-8")
    cfg = load_config()
    cfg["model"]["max_input_tokens"] = 4000
    cfg_path = tmp / "eval.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return df, parquet, cfg, cfg_path


class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df, cls.summary = load_tv2_dir(TV2)

    def test_answer_mapping(self):
        self.assertEqual([map_answer(x) for x in "1234"], list("ABCD"))
        with self.assertRaises(ValueError):
            map_answer("5")

    def test_counts_match_tv2_and_ids_are_tv2_ids(self):
        s = self.summary
        self.assertEqual(s["source_items"], {"dev": 180, "test": 720})
        self.assertEqual((s["dev"]["n_passages"], s["dev"]["n_items"]), (98, 177))
        self.assertEqual((s["test"]["n_passages"], s["test"]["n_items"]), (389, 711))
        self.assertEqual(s["dev"]["n_items_by_condition"], {"clean": 177, "strip_diacritics": 177, "swap_adjacent": 175})
        self.assertEqual(s["test"]["n_items_by_condition"], {"clean": 711, "strip_diacritics": 709, "swap_adjacent": 703})
        self.assertTrue(self.df["item_id"].str.startswith("bele-").all())
        self.assertIn(s["tv2_version_status"], ("frozen_candidate", "frozen"))
        self.assertEqual(s["split_status"], "official_tv2_" + s["tv2_version_status"])
        dev, test = set(s["dev"]["passage_ids"]), set(s["test"]["passage_ids"])
        self.assertFalse(dev & test)

    def test_missing_swap_exactly_matches_tv2_list(self):
        missing = {m[0] for m in json.loads((TV2 / "missing_pairs.json").read_text(encoding="utf-8"))}
        got = set(self.df.loc[self.df["question_swap_adjacent"] == "", "item_id"])
        self.assertEqual(got, missing)
        self.assertEqual(len(missing), 10)

    def test_conditions_change_only_the_question(self):
        with tempfile.TemporaryDirectory() as t:
            _, parquet, _, _ = make_env(Path(t))
            base = {i["item_id"]: i for i in load_split(parquet, "dev", "clean")}
            for cond, n in (("strip_diacritics", 177), ("swap_adjacent", 175)):
                items = load_split(parquet, "dev", cond)
                self.assertEqual(len(items), n)
                for it in items:
                    b = base[it["item_id"]]
                    for key in ("passage", "choice_A", "choice_B", "choice_C", "choice_D", "answer", "passage_id"):
                        self.assertEqual(it[key], b[key])
                    self.assertNotEqual(it["question"], b["question"])
            self.assertEqual([i["item_id"] for i in load_split(parquet, "dev", "clean")],
                             sorted(base))

    def test_label_check_blank_verdict_and_dev_only(self):
        with tempfile.TemporaryDirectory() as t:
            path = export_label_check(self.df, Path(t) / "label_check_20.csv")
            with path.open(encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 20)
            dev = set(self.df.loc[self.df["split"] == "dev", "item_id"])
            self.assertTrue(all(r["item_id"] in dev for r in rows))
            self.assertTrue(all(r["kết luận người kiểm (đúng/sai)"] == "" and r["ghi chú"] == "" for r in rows))
            again = export_label_check(self.df, Path(t) / "again.csv")
            self.assertEqual(path.read_bytes(), again.read_bytes())   # fixed seed => reproducible

    def test_export_preserves_human_review_and_refuses_changed_sample(self):
        with tempfile.TemporaryDirectory() as t:
            path = export_label_check(self.df, Path(t) / "labels.csv")
            with path.open(encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                fields, rows = reader.fieldnames, list(reader)
            rows[0]["kết luận người kiểm (đúng/sai)"] = "Sai"
            rows[0]["ghi chú"] = "Cần phân xử nhãn nguồn"
            with path.open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
            before = path.read_bytes()
            export_label_check(self.df, path)
            self.assertEqual(before, path.read_bytes())
            with self.assertRaises(FileExistsError):
                export_label_check(self.df, path, seed=17)


class ScoringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        _, cls.parquet, cls.cfg, _ = make_env(Path(cls.tmp.name))
        cls.items = load_split(cls.parquet, "dev", "clean", 10)
        cls.tok, cls.model, cls.meta = make_smoke_backend(cls.items, cls.cfg)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_prompt_hash_stable_and_sensitive(self):
        h = compute_prompt_hash(self.cfg)
        self.assertEqual(h, compute_prompt_hash(copy.deepcopy(self.cfg)))
        other = copy.deepcopy(self.cfg)
        other["scoring"]["label_prefix"] = " "
        self.assertNotEqual(h, compute_prompt_hash(other))
        text = render_prompt(self.items[0], self.tok, self.cfg)
        self.assertTrue(text.endswith("<|im_start|>assistant\n"))

    def test_overlong_prompt_is_rejected_before_inference(self):
        text = render_prompt(self.items[0], self.tok, self.cfg)
        with self.assertRaisesRegex(ValueError, "max_input_tokens"):
            encode_prompt(text, self.tok, 10)

    def _prompts(self, n=5):
        return [self.tok.encode(render_prompt(i, self.tok, self.cfg)) for i in self.items[:n]]

    def test_padding_side_and_logits_to_keep_do_not_change_scores(self):
        ids = {l: self.tok.encode(l) for l in LABELS}
        base = score_prompts(self.model, self._prompts(), ids, 0, "left", "cpu", True)
        for side, keep in (("right", True), ("left", False)):
            other = score_prompts(self.model, self._prompts(), ids, 0, side, "cpu", keep)
            for a, b in zip(base, other):
                for l in LABELS:
                    self.assertAlmostEqual(a[l], b[l], places=5)

    def test_multi_token_rule_is_sum_of_conditional_logprobs(self):
        ids = {l: self.tok.encode(" " + l) for l in LABELS}          # 2 tokens each
        self.assertTrue(all(len(v) == 2 for v in ids.values()))
        prompt = self._prompts(1)[0]
        got = score_prompts(self.model, [prompt], ids, 0, "left", "cpu")[0]
        for lab, (t1, t2) in ids.items():
            with torch.inference_mode():
                lp1 = torch.log_softmax(self.model(torch.tensor([prompt])).logits[0, -1].float(), -1)[t1]
                lp2 = torch.log_softmax(self.model(torch.tensor([prompt + [t1]])).logits[0, -1].float(), -1)[t2]
            self.assertAlmostEqual(got[lab], float(lp1 + lp2), places=5)
        # same result when batched with other prompts of different length
        batch = score_prompts(self.model, self._prompts(4), ids, 0, "left", "cpu")
        for lab in LABELS:
            self.assertAlmostEqual(batch[self._prompts(4).index(prompt)][lab], got[lab], places=5)

    def test_batch_invariance_and_records(self):
        res = batch_invariance.run_check(self.items[:8], self.model, self.tok, self.cfg, "cpu", "fp16")
        self.assertLess(res["batch_1_vs_8_left"]["max_abs_dlogp"], 1e-5)
        self.assertEqual(res["batch_1_vs_8_left"]["pred_changed"], 0)
        self.assertEqual(res["left_vs_right_padding_batch8"]["pred_changed"], 0)
        recs = score_items(self.items[:4], self.model, self.tok, self.cfg, device="cpu", prompt_hash="h",
                           config_id="fp16", seed=0, condition="clean", batch_size=3)
        for r in recs:
            self.assertEqual(r["pred"], max(LABELS, key=lambda l: r[f"logp_{l}"]))
            self.assertEqual(r["correct"], r["pred"] == r["answer"])
            self.assertTrue(all(math.isfinite(r[f"logp_{l}"]) for l in LABELS))
            self.assertFalse(r["truncated"])


class RunEvalAndQATests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        _, self.parquet, self.cfg, self.cfg_path = make_env(self.tmp)
        self.out = self.tmp / "per_item"

    def tearDown(self):
        self._tmp.cleanup()

    def run_cli(self, *extra, config_id="fp16", condition="clean", split="dev"):
        return run_eval.main(["--config_id", config_id, "--condition", condition, "--split", split, "--smoke",
                              "--config", str(self.cfg_path), "--dataset", str(self.parquet),
                              "--output_dir", str(self.out), *extra])

    def test_test_split_is_locked_and_fp16_has_one_reference(self):
        with self.assertRaises(PermissionError):
            self.run_cli(split="test")
        with self.assertRaises(PermissionError):
            self.run_cli("--allow_test", split="test")      # yaml still says allow_test_eval: false
        with self.assertRaises(ValueError):
            self.run_cli("--seed", "17")                     # fp16 only has the shared reference run
        with self.assertRaises(ValueError):
            self.run_cli("--seed", "99", config_id="mixed_random")

    def test_resume_recovers_partial_line_and_refuses_changed_identity(self):
        self.run_cli("--limit", "12")
        jsonl = next(self.out.glob("*.jsonl"))
        meta = next(self.out.glob("*.meta.json"))
        lines = jsonl.read_text(encoding="utf-8").splitlines()
        jsonl.write_text("\n".join(lines[:7]) + "\n" + lines[7][:25], encoding="utf-8")     # killed mid-write
        m = json.loads(meta.read_text(encoding="utf-8"))
        m["status"] = "interrupted"
        meta.write_text(json.dumps(m), encoding="utf-8")
        with self.assertRaises(FileExistsError):
            self.run_cli("--limit", "12")                    # no --resume
        with self.assertRaises(ValueError):
            self.run_cli("--limit", "13", "--resume")        # different item set
        self.run_cli("--limit", "12", "--resume")
        final = json.loads(meta.read_text(encoding="utf-8"))
        self.assertEqual((final["status"], final["n_items"], final["resumed_rows"], final["recovered_partial_line"]),
                         ("complete", 12, 7, True))
        rows = [json.loads(l) for l in jsonl.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len({r["item_id"] for r in rows}), 12)

    def test_qa_checks_pass_and_catch_tampering(self):
        for cond in CONDITIONS:
            self.run_cli(condition=cond)
        self.run_cli("--seed", "17", config_id="clean_random")
        rep = qa_checks.run(self.out, self.parquet, self.cfg, "dev", include_smoke=True)
        self.assertTrue(rep["ok"], [c for c in rep["checks"] if not c["ok"]])
        self.assertEqual({(r["condition"], r["n"]) for r in rep["runs"] if r["config_id"] == "fp16"},
                         {("clean", 177), ("strip_diacritics", 177), ("swap_adjacent", 175)})
        self.assertTrue(rep["comparisons"])
        self.assertEqual(rep["common_ids_across_conditions"], 175)
        # smoke runs are ignored by default
        self.assertFalse(qa_checks.run(self.out, self.parquet, self.cfg, "dev")["ok"])
        # tamper: flip a prediction without updating argmax / checksum
        jsonl = next(self.out.glob("fp16__seed-0__clean__dev__smoke.jsonl"))
        rows = [json.loads(l) for l in jsonl.read_text(encoding="utf-8").splitlines()]
        rows[0]["pred"] = next(l for l in LABELS if l != rows[0]["pred"])
        jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        bad = qa_checks.run(self.out, self.parquet, self.cfg, "dev", include_smoke=True)
        self.assertFalse(bad["ok"])

    def test_completed_resume_checks_checksums_and_runtime_config(self):
        self.run_cli("--limit", "12")
        with self.assertRaisesRegex(ValueError, "execution_sha256"):
            self.run_cli("--limit", "12", "--resume", "--batch_size", "2")
        jsonl = next(self.out.glob("*.jsonl"))
        rows = [json.loads(l) for l in jsonl.read_text(encoding="utf-8").splitlines()]
        rows[0]["logp_A"] -= .1
        jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            self.run_cli("--limit", "12", "--resume")

    def test_read_done_recovers_interrupted_utf8_and_keeps_backup(self):
        path = self.tmp / "partial.jsonl"
        path.write_bytes(b'{"item_id":"ok"}\n' + '{"text":"Việt'.encode("utf-8")[:-2])
        rows, recovered = run_eval.read_done(path)
        self.assertTrue(recovered)
        self.assertEqual(rows, [{"item_id": "ok"}])
        self.assertTrue(path.with_suffix(".partial.bak").exists())

    def test_bench_measure_smoke(self):
        items = load_split(self.parquet, "dev", "clean", 20)
        tok, model, _ = make_smoke_backend(items, self.cfg)
        prompts = [tok.encode(render_prompt(i, tok, self.cfg)) for i in items]
        res = bench.measure(bench.toy_generate_fn(model), prompts, warmup=2, runs=3, min_new=4, max_new=4, device="cpu")
        self.assertEqual(len(res["runs"]), 3)
        self.assertTrue(all(r["generated_tokens_total"] == 80 and r["ttft_ms_mean"] > 0 for r in res["runs"]))


if __name__ == "__main__":
    unittest.main()
