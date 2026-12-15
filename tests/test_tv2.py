import csv
import json
import unittest
from collections import Counter
from pathlib import Path

from vi_typo_calib.data import NOISE_TYPES, file_digest, read_jsonl, validate_candidates
from vi_typo_calib.noise import variants


class TestWeekOne(unittest.TestCase):
    root = Path(__file__).resolve().parents[1] / "data" / "tv2"

    def test_protected_and_reproducible(self):
        text = "Văn bản tháng tám năm 2026 có tên Hà Nội và cụm đặc biệt"
        protected = [(text.index("đặc"), len(text))]
        noisy, meta = variants(text, "sample", 17, protected)
        self.assertEqual((noisy, meta), variants(text, "sample", 17, protected))
        self.assertEqual(set(noisy), set(NOISE_TYPES))
        for value in noisy.values():
            self.assertNotEqual(value, text)
            for start, end in meta["protected"]:
                self.assertEqual(value[start:end], text[start:end])
        self.assertEqual(variants("Xavier Zayat là ai?", "short", 17)[0], {"strip_diacritics": "Xavier Zayat la ai?"})

    @unittest.skipUnless(root.exists(), "Kaggle TV1 tải dữ liệu riêng")
    def test_handoff(self):
        version = json.loads((self.root / "version.json").read_text(encoding="utf-8"))
        for name, expected in version["sha256"].items():
            self.assertEqual(file_digest(self.root / name), expected, name)
        pool = read_jsonl(self.root / "candidates.jsonl")
        self.assertEqual(len({r["document_id"] for r in pool}), 1000)
        calibration = read_jsonl(self.root / "calibration_manifest.jsonl")
        self.assertEqual(calibration, [
            {k: row[k] for k in ("id", "document_id", "source", "split")} for row in pool
        ])
        self.assertEqual(pool[:20], read_jsonl(self.root / "pilot20.jsonl"))
        docs = set()
        questions = {}
        missing = set()
        for split in ("dev", "test"):
            rows = read_jsonl(self.root / f"{split}.jsonl")
            self.assertEqual(len(rows), version["questions"][split])
            self.assertTrue(all(row["split"] == split for row in rows))
            manifest = read_jsonl(self.root / f"{split}_manifest.jsonl")
            self.assertEqual(manifest, [{k: row[k] for k in manifest[0]} for row in rows])
            ids = {row["document_id"] for row in rows}
            self.assertTrue(docs.isdisjoint(ids))
            docs.update(ids)
            for row in rows:
                qid = row["question_id"]
                self.assertNotIn(qid, questions)
                questions[qid] = row
                for kind in NOISE_TYPES:
                    if kind not in row["noisy_questions"]:
                        missing.add((qid, kind))
        self.assertEqual(len(questions), 900)
        self.assertEqual(docs, set(json.loads((self.root / "exclude_documents.json").read_text())))
        validate_candidates(pool, docs)
        excluded = json.loads((self.root / "missing_pairs.json").read_text())
        self.assertEqual(missing, {(qid, kind) for qid, kind, reason in excluded})
        pair_sets = []
        for person in ("tv1", "tv2"):
            with (self.root / f"review_{person}.csv").open(encoding="utf-8-sig") as f:
                pairs = list(csv.DictReader(f))
            self.assertEqual(len({p["question_id"] for p in pairs}), 100)
            self.assertEqual(Counter(p["noise_type"] for p in pairs), dict.fromkeys(NOISE_TYPES, 50))
            pair_sets.append({p["pair_id"] for p in pairs})
            for pair in pairs:
                if pair["decision"]:
                    self.assertIn(pair["reviewer"], version["reviewers"][person])
                else:
                    self.assertEqual(pair["reviewer"], person)
                self.assertEqual(pair["pair_id"], pair["question_id"] + "/" + pair["noise_type"])
                row = questions[pair["question_id"]]
                self.assertEqual(pair["document_id"], row["document_id"])
                self.assertEqual(pair["clean_question"], row["question"])
                self.assertEqual(pair["noisy_question"], row["noisy_questions"][pair["noise_type"]])
        self.assertEqual(pair_sets[0], pair_sets[1])
