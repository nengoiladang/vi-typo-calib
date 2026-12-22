import copy
import tempfile
import unittest
from pathlib import Path

from quant.batch_runner import discover_manifests, validate_jobs
from quant.manifest_adapter import load_quant_config
from vi_typo_calib.data import VARIANTS, digest, write_json
from vi_typo_calib.selection import allocate_quotas, build_manifests, sample_tokens, top_pool


def scored_pool():
    rows = []
    for index in range(200):
        row = {"id": f"id-{index:03d}", "document_id": f"doc-{index:03d}", "source": "test-fixture",
               "stratum": "a" if index < 100 else "b", "candidate_sha256": digest(index),
               "prefix_lengths": {name: 448 for name in VARIANTS},
               "token_ids": {name: [index + 1] * 512 for name in VARIANTS},
               "sensitivity": {"strip_diacritics": float(index), "swap_adjacent": float(-index)}}
        rows.append(row)
    return rows


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.rows = scored_pool()
        self.metadata = {"config": {"max_sequence_tokens": 512, "protocol_version": "test"},
                         "run_id": "fixture", "scores_sha256": "fixture", "synthetic_run": True,
                         "model": {"model_id": "synthetic"}}

    def build(self, rows=None, **kwargs):
        return build_manifests(rows if rows is not None else self.rows, self.metadata,
                               token_budget=kwargs.get("token_budget", 65536),
                               seeds=kwargs.get("seeds", [17, 42, 2026]), top_fraction=0.25)

    def test_exact_65536_all_seeds_common_clean_and_source_quotas(self):
        manifests = self.build()
        self.assertEqual(len(manifests), 9)
        for seed in (17, 42, 2026):
            group = {m["method"]: m for m in manifests if m["seed"] == seed}
            a, b = group["mixed_random"], group["mixed_sensitive"]
            self.assertEqual([e for e in a["entries"] if e["variant"] == "clean"],
                             [e for e in b["entries"] if e["variant"] == "clean"])
            self.assertEqual(a["token_totals"], {"clean": 32768, "strip_diacritics": 16384, "swap_adjacent": 16384})
            self.assertEqual(a["stratum_quarter_quotas"], b["stratum_quarter_quotas"])
            for manifest in group.values():
                self.assertEqual(sum(e["useful_tokens"] for e in manifest["entries"]), 65536)
                seen = set()
                for entry in manifest["entries"]:
                    self.assertEqual(len(entry["token_ids"]), entry["useful_tokens"])
                    self.assertLessEqual(entry["useful_tokens"], 512)
                    self.assertNotIn((entry["id"], entry["variant"]), seen)
                    seen.add((entry["id"], entry["variant"]))
            for entry in b["entries"]:
                if entry["variant"] != "clean":
                    self.assertIn(entry["id"], b["top_pool_audit"][entry["stratum"]][entry["variant"]]["top_ids"])

    def test_same_seed_is_invariant_to_input_order_but_other_seed_changes_samples(self):
        a = self.build()
        b = self.build(list(reversed(self.rows)))
        self.assertEqual(a, b)
        first = [e["id"] for e in a[2]["entries"]]
        second = [e["id"] for e in a[5]["entries"]]
        self.assertNotEqual(first, second)

    def test_batch_accepts_different_article_urls_but_checks_each_stratum(self):
        for row in self.rows:
            row["source"] = "https://vi.wikipedia.org/wiki/" + row["document_id"]
        _, random_mix, sensitive_mix = self.build(seeds=[17])
        methods = ["mixed_random", "mixed_sensitive"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for m in (random_mix, sensitive_mix):
                write_json(root / f"{m['method']}.seed-17.json", m)
            jobs = discover_manifests(root, methods, [17])
            self.assertEqual(len(validate_jobs(jobs, load_quant_config(), True)), 2)

            # Keep the overall 50/25/25 mix intact but move one noisy sample across strata.
            entry = next(e for e in sensitive_mix["entries"] if e["variant"] == "strip_diacritics")
            entry["stratum"] = "b" if entry["stratum"] == "a" else "a"
            sensitive_mix.pop("manifest_sha256")
            sensitive_mix["manifest_sha256"] = digest(sensitive_mix)
            write_json(root / "mixed_sensitive.seed-17.json", sensitive_mix)
            with self.assertRaisesRegex(ValueError, "stratum"):
                validate_jobs(jobs, load_quant_config(), True)

    def test_top_quartile_per_error_and_tie_break(self):
        pool = copy.deepcopy(self.rows[:5])
        for row in pool:
            row["sensitivity"]["strip_diacritics"] = -1.0
        self.assertEqual([r["id"] for r in top_pool(list(reversed(pool)), "strip_diacritics", 0.25)],
                         ["id-000", "id-001"])
        self.assertEqual(top_pool(self.rows[:100], "strip_diacritics", 0.25)[0]["id"], "id-099")
        self.assertEqual(top_pool(self.rows[:100], "swap_adjacent", 0.25)[0]["id"], "id-000")

    def test_largest_remainder_is_exact(self):
        self.assertEqual(allocate_quotas(5, {"b": 1, "a": 1, "c": 1}), {"a": 2, "b": 2, "c": 1})
        quotas = allocate_quotas(16384, {"small": 1, "medium": 7, "large": 31})
        self.assertEqual(sum(quotas.values()), 16384)

    def test_trim_only_continuation_and_never_reuse_candidates(self):
        entries = sample_tokens(self.rows[:3], "strip_diacritics", 1020, 17, "trim-test")
        self.assertEqual(sum(e["useful_tokens"] for e in entries), 1020)
        self.assertTrue(any(e["useful_tokens"] < e["original_tokens"] for e in entries))
        lookup = {r["id"]: r for r in self.rows}
        for entry in entries:
            self.assertGreaterEqual(entry["continuation_tokens_kept"], 1)
            self.assertEqual(entry["token_ids"][:448], lookup[entry["id"]]["token_ids"]["strip_diacritics"][:448])

    def test_infeasible_budget_and_invalid_protocol_fail(self):
        with self.assertRaisesRegex(ValueError, "only"):
            sample_tokens(self.rows[:1], "clean", 1024, 17, "capacity")
        with self.assertRaisesRegex(ValueError, "retain all selected prefixes"):
            sample_tokens(self.rows[:2], "clean", 513, 17, "small-quota")
        with self.assertRaisesRegex(ValueError, "divisible"):
            self.build(token_budget=65535)
        with self.assertRaisesRegex(ValueError, "unique"):
            self.build([self.rows[0], self.rows[0]])
        with self.assertRaisesRegex(ValueError, "distinct"):
            self.build(seeds=[17, 17])


if __name__ == "__main__":
    unittest.main()
