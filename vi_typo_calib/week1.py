"""Dựng kho hiệu chuẩn và bộ đọc hiểu tiếng Việt cho tuần 1."""
import argparse
import csv
import json
import random
import re
import shutil
from tempfile import TemporaryDirectory
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from urllib.request import urlopen

import pyarrow.parquet as pq
from tokenizers import Tokenizer

from .data import (NOISE_TYPES, digest, file_digest, load_config, prepare_candidate,
                   read_jsonl, validate_candidates)
from .noise import variants

WIKI = "b04c8d1ceb2f5cd4588862100d08de323dccfbaa"
BELE = "c8e56b6fb6e58e7000e648ffb8828375ac7c059b"
QWEN = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
FILES = {
    "wiki.parquet": (f"datasets/wikimedia/wikipedia/resolve/{WIKI}/20231101.vi/train-00000-of-00004.parquet",
                     "ec53cc9899be9287b10785c794745eeef94b2df52970ba2ebd1808bfa8d1599a"),
    "belebele.jsonl": (f"datasets/facebook/belebele/resolve/{BELE}/data/vie_Latn.jsonl",
                       "7c93436c0551a0a66f38e2c7ab7386accb23cced283f77300e50164105dbf88c"),
    "tokenizer.json": (f"Qwen/Qwen2.5-1.5B-Instruct/resolve/{QWEN}/tokenizer.json",
                       "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"),
}
CACHE = Path(".cache/raw")


def fetch():
    CACHE.mkdir(parents=True, exist_ok=True)
    for name, (url, expected) in FILES.items():
        path = CACHE / name
        if not path.exists():
            tmp = path.with_suffix(".part")
            with urlopen("https://huggingface.co/" + url, timeout=120) as src, tmp.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            if file_digest(tmp) != expected:
                raise ValueError(name)
            tmp.replace(path)
        elif file_digest(path) != expected:
            raise ValueError(f"Checksum sai: {path}")


def write_json(path, value):
    # Giữ checksum giống nhau khi chạy trên Windows và Linux.
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8", newline="\n")


def save(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False, separators=(",", ":")), file=stream)


# Các tên có thành phần viết thường trong câu hỏi Belebele.
NAMES = re.compile(
    r"Cách mạng (?:Pháp|Iran)|Chiến tranh Cách mạng|Thành phố Vatican|"
    r"Thung lũng Cochamó|Bản Tuyên ngôn Độc lập|Con đường băng qua Nam Cực|"
    r"Hội chợ thế giới|Triển lãm quốc tế|Chủ nghĩa Thần bí|Di sản Thế giới|"
    r"Chủ nghĩa lãng mạn|La-tinh"
)


def split_questions(seed):
    rows = read_jsonl(CACHE / "belebele.jsonl")
    if len(rows) != 900:
        raise ValueError("Thiếu câu hỏi")
    for row in rows:
        doc = "bele-" + digest(row["flores_passage"])[:16]
        row.update(document_id=doc, question_id=doc + "-" + str(row["question_number"]))
    docs = sorted({row["document_id"] for row in rows})
    dev = set(random.Random(seed).sample(docs, round(len(docs) * .2)))
    if len(set(row["question_id"] for row in rows)) != len(rows):
        raise ValueError("Trùng ID câu hỏi")
    for row in rows:
        row["split"] = "dev" if row["document_id"] in dev else "test"
    return rows, docs


class PassageIndex:
    """So khớp theo cụm 5 từ trên phần văn bản chung ngắn hơn."""
    def __init__(self):
        self.postings = defaultdict(list)
        self.length = {}
        self.exact = {}

    def check(self, doc, text, *, reference=False):
        words = re.findall(r"\w+", unicodedata.normalize("NFC", text).casefold())
        key = digest(words)
        if not reference and key in self.exact:
            return "exact", self.exact[key], 1
        grams = set(zip(*(words[i:] for i in range(5))))
        hits = Counter(other for gram in grams for other in self.postings.get(gram, ()))
        for other, n in sorted(hits.items()):
            score = n / min(len(grams), self.length[other])
            if not reference and score >= .5:
                return "near", other, score
        self.exact[key] = doc
        self.length[doc] = len(grams)
        for gram in grams:
            self.postings[gram].append(doc)


class Qwen:
    def __init__(self, tokenizer_path=None):
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path or CACHE / "tokenizer.json"))
        self.all_special_ids = list(self.tokenizer.get_added_tokens_decoder())

    def encode(self, text, add_special_tokens=False):
        return self.tokenizer.encode(text, add_special_tokens=add_special_tokens).ids


def candidates(index, seed, config):
    qwen = Qwen()
    pool, rejected, lengths = [], [], []
    batch = next(pq.ParquetFile(CACHE / "wiki.parquet").iter_batches(batch_size=10000))
    order = list(range(len(batch)))
    random.Random(seed).shuffle(order)
    seen = set()
    for i in order:
        article = batch.slice(i, 1).to_pylist()[0]
        doc = "viwiki-" + str(article["id"])
        text = " ".join(unicodedata.normalize("NFC", article["text"]).split()[:320])
        if doc in seen:
            rejected.append([doc, "repeated_id"])
            continue
        seen.add(doc)
        encoding = qwen.tokenizer.encode(text, add_special_tokens=False)
        if len(encoding.ids) < 240:
            rejected.append([doc, "short"])
            continue
        boundary = min(380, len(encoding.ids) - 75)
        cut = text.rfind(" ", 0, encoding.offsets[boundary][0] + 1)
        end = text.find(" ", encoding.offsets[boundary + 70][1])
        if cut <= 0:
            rejected.append([doc, "no_boundary"])
            continue
        prefix, target = text[:cut], text[cut:end if end > 0 else None]
        duplicate = index.check(doc, prefix + target)
        if duplicate:
            rejected.append([doc, *duplicate])
            continue
        noisy, meta = variants(prefix, doc, seed)
        if len(noisy) != 2:
            rejected.append([doc, "no_eligible_word"])
            continue
        row = dict(id=doc, document_id=doc, source=article["url"], title=article["title"],
                   revision=WIKI, snapshot="20231101.vi", license="CC BY-SA 3.0",
                   stratum="viwiki", synthetic=False, split="calibration",
                   clean_prefix=prefix, continuation=target, noisy_prefixes=noisy,
                   noise_metadata=meta)
        prepared = prepare_candidate(row, qwen, config)
        lengths.extend(map(len, prepared["token_ids"].values()))
        pool.append(row)
        if len(pool) == 1000:
            return pool, rejected, [min(lengths), max(lengths)]
    raise ValueError("Thiếu đoạn hợp lệ")


def review(rows, out, seed):
    pairs = []
    rng = random.Random(seed)
    used = set()
    for kind in NOISE_TYPES:
        eligible = [r for r in rows if r["question_id"] not in used and len(r["noisy_questions"]) == 2]
        for row in rng.sample(eligible, 50):
            qid = row["question_id"]
            used.add(qid)
            pairs.append([qid + "/" + kind, qid, row["document_id"], kind,
                          row["question"], row["noisy_questions"][kind]])
    for person in ("tv1", "tv2"):
        with (out / f"review_{person}.csv").open("x", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow("pair_id question_id document_id noise_type clean_question noisy_question "
                            "reviewer decision reason reviewed_at adjudication".split())
            for pair in pairs:
                writer.writerow(pair + [person, "", "", "", ""])


def build(out, seed):
    if out.exists():
        raise FileExistsError(f"Đã có dữ liệu tại {out}, hãy chọn thư mục mới")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        staging = Path(tmp) / "data"
        prepare(staging, seed)
        staging.rename(out)


def prepare(out, seed):
    fetch()
    rows, docs = split_questions(seed)
    index = PassageIndex()
    for doc, passage in {r["document_id"]: r["flores_passage"] for r in rows}.items():
        index.check(doc, passage, reference=True)
    pool, rejected, lengths = candidates(index, seed, load_config("configs/tv1_week1.json"))
    validate_candidates(pool, set(docs))
    exclusions = []
    for row in rows:
        protected = [m.span() for m in NAMES.finditer(row["question"])]
        noisy, metadata = variants(row["question"], row["question_id"], seed, protected)
        row.update(noisy_questions=noisy, noise_metadata=metadata)
        for kind in NOISE_TYPES:
            if kind not in noisy:
                exclusions.append([row["question_id"], kind, "no_eligible_word"])
    out.mkdir(parents=True)
    save(out / "candidates.jsonl", pool)
    save(out / "pilot20.jsonl", pool[:20])
    save(out / "calibration_manifest.jsonl",
         ({k: r[k] for k in ("id", "document_id", "source", "split")} for r in pool))
    write_json(out / "exclude_documents.json", docs)
    save(out / "dedup.jsonl", (dict(document_id=d, reason=why, match=match)
                              for d, why, *match in rejected))
    write_json(out / "missing_pairs.json", exclusions)
    for split in ("dev", "test"):
        subset = [r for r in rows if r["split"] == split]
        save(out / f"{split}.jsonl", subset)
        save(out / f"{split}_manifest.jsonl",
             ({k: r[k] for k in ("question_id", "document_id", "split")} for r in subset))
    review(rows, out, seed)
    write_json(out / "version.json", dict(
        status="pending_independent_review", seed=seed, sources=FILES,
        initial_collection_date="2026-12-06", calibration=len(pool), sequence_tokens_min_max=lengths,
        questions=Counter(r["split"] for r in rows), rejected=Counter(r[1] for r in rejected),
        missing_pairs=len(exclusions),
        sha256={p.name: file_digest(p) for p in sorted(out.iterdir()) if not p.name.startswith("review_")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    build(args.output, args.seed)
