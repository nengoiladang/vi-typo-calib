import csv
import unittest
from collections import Counter

from eval.src.prompt import build_messages, load_config
from scripts.tv2_week2 import ROOT, TV2, balance_choices, behavioral, margin, read_json
from vi_typo_calib.data import NOISE_TYPES, file_digest, read_jsonl


class WeekTwoTests(unittest.TestCase):
    def test_groups_and_prompt(self):
        plan = read_json(ROOT / "configs/tv1_week2.json")
        inputs, report = behavioral(ROOT / "data", 17, plan["behavioral_groups_digest"])
        self.assertEqual(inputs, read_jsonl(TV2 / "week2/behavioral_inputs.jsonl"))
        self.assertEqual(report, read_json(TV2 / "week2/audit.json")["behavioral"])
        self.assertEqual(len(inputs), 4 * report["groups"])
        self.assertEqual(len({r["item_id"] for r in inputs}), len(inputs))
        config = load_config()
        for row in inputs:
            self.assertNotIn("rationale", row)
            self.assertIn(row["question"], build_messages(row, config)[1]["content"])
        self.assertEqual(len([x for x in inputs if x["group_id"].startswith("tv2-")]), 20)

    def test_reorder_preserves_semantics(self):
        groups = read_jsonl(TV2 / "behavioral.jsonl") * 4
        groups = [dict(g) for g in groups]
        for key in ("answer", "directional_answer"):
            for group in groups:
                group[key + "_text"] = group["choices"][group[key]]
        balance_choices(groups)
        for key in ("answer", "directional_answer"):
            self.assertEqual(Counter(g[key] for g in groups), dict.fromkeys("ABCD", 5))
            for group in groups:
                self.assertEqual(group["choices"][group[key]], group[key + "_text"])
                self.assertEqual(len(set(group["choices"].values())), 4)

    def test_margin_uses_gold_even_if_wrong(self):
        self.assertEqual(margin(dict(answer="C", pred="B", logp_A=-3, logp_B=-1,
                                     logp_C=-5, logp_D=-2)), -4)

    def test_exported_dev_pairs(self):
        out = TV2 / "week2"
        audit = read_json(out / "audit.json")
        self.assertEqual(audit["active_sha256"], file_digest(TV2 / "active_manifest.jsonl"))
        for name, sha in audit["sha256"].items():
            self.assertEqual(file_digest(out / name), sha)
        allowed = {(q["question_id"], q["document_id"], k)
                   for q in read_jsonl(TV2 / "active_manifest.jsonl") if q["split"] == "dev"
                   for k in q["conditions"] if k in NOISE_TYPES}
        with (out / "dev_tir.csv").open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), len(allowed))
        self.assertEqual({(r["item_id"], r["passage_id"], r["condition"]) for r in rows}, allowed)
        for r in rows:
            self.assertAlmostEqual(float(r["tir"]), int(r["noisy_tokens"]) / int(r["clean_tokens"]) - 1)
