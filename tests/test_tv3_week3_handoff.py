import io
import unittest
from zipfile import ZipFile

from scripts.build_tv3_handoff import check_sources, inference_costs


class HandoffTests(unittest.TestCase):
    def test_resume_counts_only_new_scores_in_timing(self):
        rows = [dict(code="F", condition="clean", n_items="711", resumed_rows="672", elapsed_seconds="3.614"),
                dict(code="F", condition="swap_adjacent", n_items="703", resumed_rows="0", elapsed_seconds="47.076")]
        costs = inference_costs(rows)
        self.assertEqual(costs["timed_predictions"], 39 + 703)
        self.assertEqual(costs["resumed_predictions_by_run"], {"F.clean": 672})
        self.assertEqual(costs["recorded_scoring_seconds"], 50.69)
        self.assertFalse(costs["timing_complete"])
        self.assertTrue(inference_costs(rows[1:])["timing_complete"])

    def test_invalid_resume_count(self):
        for reused in (-1, 712):
            with self.assertRaisesRegex(ValueError, "resumed predictions"):
                inference_costs([dict(n_items=711, resumed_rows=reused)])

    def archive(self, files):
        buffer = io.BytesIO()
        with ZipFile(buffer, "w") as z:
            for name, content in files.items():
                z.writestr(name, content)
        result = ZipFile(buffer)
        self.addCleanup(result.close)
        return result

    def test_reject_unrelated_benchmark(self):
        source = self.archive({"SHA256SUMS": "test"})
        test = self.archive({"input_checksums.txt": "test"})
        benchmark = self.archive({"SHA256SUMS": "other"})
        with self.assertRaisesRegex(ValueError, "manifests differ"):
            check_sources(source, test, benchmark)

    def test_reject_altered_input_even_when_manifests_match(self):
        manifest = "0" * 64 + "  example.csv\n"
        source = self.archive({"SHA256SUMS": manifest, "example.csv": "changed"})
        test = self.archive({"input_checksums.txt": manifest})
        benchmark = self.archive({"SHA256SUMS": manifest})
        with self.assertRaisesRegex(ValueError, "bundle differs"):
            check_sources(source, test, benchmark)
