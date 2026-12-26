"""Kiểm dữ liệu TV2 trên CPU. Chỉ đọc điểm FP16 của dev, giữ nguyên bản phát hành."""
import argparse
import hashlib
import math
import random
import sys
from collections import Counter
from pathlib import Path
from statistics import fmean, median
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.src.data_belebele import check_dataset, load_split
from eval.src.prompt import compute_prompt_hash, load_config as prompt_config
from quant.manifest_adapter import load_and_validate_manifest, load_quant_config, summarize_records
from scripts.tv1_week2 import check_behavioral, read_json, write_table
from vi_typo_calib.data import (NOISE_TYPES, VARIANTS, digest, file_digest, load_config,
                                prepare_candidate, read_jsonl, validate_candidates)
from vi_typo_calib.review import compare_reviews
from vi_typo_calib.scoring import load_score_run
from vi_typo_calib.selection import build_manifests, sample_tokens
from vi_typo_calib.selection_analysis import spearman
from vi_typo_calib.week1 import FILES, QWEN, WIKI, Qwen, save, write_json

TV2 = ROOT / "data/tv2"
PARQUET = ROOT / "eval/data/belebele_vie.parquet"


def tokenizer(path):
    url, checksum = FILES["tokenizer.json"]
    if not path.exists():
        with urlopen("https://huggingface.co/" + url, timeout=90) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != checksum:
            raise ValueError("Sai checksum tokenizer Qwen")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    if file_digest(path) != checksum:
        raise ValueError(f"Tokenizer khác phiên bản đã chốt: {path}")
    return Qwen(path)


def balance_choices(groups):
    """Đổi thứ tự lựa chọn của cả nhóm, giữ nguyên nội dung hai đáp án."""
    for field in ("answer", "directional_answer"):
        if Counter(g[field] for g in groups) != dict.fromkeys("ABCD", 5):
            break
    else:
        return
    shuffled = groups.copy()
    random.Random(17).shuffle(shuffled)
    for i, group in enumerate(shuffled):
        # Mỗi vị trí đúng xuất hiện 5 lần. Xoay vị trí DIR giữa các nhóm.
        clean = "ABCD"[i % 4]
        changed = "ABCD"[(i + 1 + (i // 4) % 3) % 4]
        original = group["choices"]
        order = {clean: group["answer"], changed: group["directional_answer"]}
        remaining = iter(k for k in "ABCD" if k not in set(order.values()))
        group["choices"] = {k: original[order[k] if k in order else next(remaining)] for k in "ABCD"}
        group.update(answer=clean, directional_answer=changed)


def behavioral(data, seed, tv1_digest):
    groups = []
    missing = []
    for member in ("tv1", "tv2", "tv3", "tv4"):
        path = data / member / "behavioral.jsonl"
        if not path.exists() and member in ("tv3", "tv4"):
            missing.append(member)
            continue
        rows = read_jsonl(path)
        if member == "tv1" and digest(rows) != tv1_digest:
            raise ValueError("Năm nhóm TV1 khác cấu hình đã chốt")
        check_behavioral(rows, seed)
        for row in rows:
            fields = [row["passage"], row["rationale"], *row["choices"].values(),
                      *(row[k] for k in (*VARIANTS, "directional"))]
            if not row["group_id"].startswith(member + "-") or not all(x.strip() for x in fields):
                raise ValueError(f"Thiếu trường hoặc sai ID: {row['group_id']}")
        groups.extend(rows)
    if len({g["passage"].casefold().strip() for g in groups}) != len(groups):
        raise ValueError("Trùng đoạn trong bộ câu phụ")
    # Khi đủ bốn bộ, phân đều nhãn của câu gốc và câu đổi nghĩa nếu cần.
    if not missing:
        balance_choices(groups)
    inputs = []
    for g in groups:
        for kind in (*VARIANTS, "directional"):
            answer = g["directional_answer"] if kind == "directional" else g["answer"]
            inputs.append(dict(item_id=g["group_id"] + "/" + kind, group_id=g["group_id"],
                               condition=kind, passage=g["passage"], question=g[kind],
                               **{"choice_" + k: g["choices"][k] for k in "ABCD"}, answer=answer))
    labels = Counter(row["answer"] for row in inputs)
    return inputs, dict(groups=len(groups), inputs=len(inputs), missing_members=missing,
                        labels=labels, balanced=len(set(labels.values())) == 1 and len(labels) == 4,
                        groups_digest=digest(groups))


def margin(row):
    scores = {k: row["logp_" + k] for k in "ABCD"}
    if not all(map(math.isfinite, scores.values())) or scores[row["pred"]] != max(scores.values()):
        raise ValueError(f"Điểm nhãn không hợp lệ: {row['item_id']}")
    correct = scores.pop(row["answer"])
    return correct - max(scores.values())


def dev_pairs(qwen):
    prompt = compute_prompt_hash(prompt_config())
    by_kind = {}
    sources = {}
    for kind in VARIANTS:
        base = ROOT / "eval/results/per_item" / f"fp16__seed-0__{kind}__dev"
        meta = read_json(base.with_suffix(".meta.json"))
        path = base.with_suffix(".jsonl")
        expected = dict(status="complete", config_id="fp16", seed=0, split="dev", condition=kind,
                        synthetic_run=False, model_revision=QWEN, prompt_hash=prompt,
                        jsonl_sha256=file_digest(path))
        if any(meta.get(k) != v for k, v in expected.items()):
            raise ValueError(f"Sai nguồn FP16 dev: {kind}")
        sources[path.name] = meta["jsonl_sha256"]
        raw = read_jsonl(path)
        saved = {p["item_id"]: p for p in raw}
        if len(raw) != len(saved) or len(raw) != meta["n_items"]:
            raise ValueError(f"Trùng hoặc thiếu dự đoán {kind}")
        by_kind[kind] = {}
        for item in load_split(PARQUET, "dev", kind):
            key = item["item_id"]
            pred = saved[key]
            fields = ("passage_id", "question_variant_hash", "answer", "split", "condition")
            if (any(pred[k] != item[k] for k in fields) or pred["truncated"]
                    or pred["prompt_hash"] != prompt or pred["config_id"] != "fp16" or pred["seed"] != 0):
                raise ValueError(f"Dự đoán lệch dữ liệu: {key}/{kind}")
            ids = qwen.encode(item["question"], add_special_tokens=False)
            by_kind[kind][key] = (pred, ids)
    rows = []
    summary = {}
    for kind in NOISE_TYPES:
        pairs = []
        for key, (noisy, ids) in by_kind[kind].items():
            clean, original = by_kind["clean"][key]
            if not original or ids == original or clean["answer"] != noisy["answer"]:
                raise ValueError(f"Cặp lỗi không hợp lệ: {key}")
            pairs.append(dict(item_id=key, passage_id=clean["passage_id"], condition=kind,
                              clean_tokens=len(original), noisy_tokens=len(ids),
                              tir=(len(ids) - len(original)) / len(original),
                              gold=clean["answer"], clean_pred=clean["pred"], noisy_pred=noisy["pred"],
                              margin_drop=margin(clean) - margin(noisy)))
        tir = [p["tir"] for p in pairs]
        drops = [p["margin_drop"] for p in pairs]
        summary[kind] = dict(pairs=len(pairs), mean_tir=fmean(tir), median_tir=median(tir),
                             min_tir=min(tir), max_tir=max(tir), equal_length=tir.count(0),
                             mean_margin_drop=fmean(drops), spearman=spearman(tir, drops),
                             changed_answer=sum(p["clean_pred"] != p["noisy_pred"] for p in pairs),
                             drop_same_answer=sum(p["margin_drop"] > 0 and p["clean_pred"] == p["noisy_pred"]
                                                  for p in pairs))
        rows.extend(pairs)
    return rows, summary, sources


def edit_rates(rows):
    result = {}
    for kind in NOISE_TYPES:
        edits = [row["noise_metadata"][kind] for row in rows]
        n = sum(e["eligible"] for e in edits)
        changed = sum(e["changed"] for e in edits)
        result[kind] = dict(eligible=n, changed=changed, rate=changed / n)
    return result


def audit_source(version):
    summary = check_dataset(PARQUET, TV2)
    if set(summary["dev"]["passage_ids"]) & set(summary["test"]["passage_ids"]):
        raise ValueError("Có đoạn chung giữa dev và test")
    active = read_jsonl(TV2 / "active_manifest.jsonl")
    common = Counter(r["split"] for r in active if set(r["conditions"]) == set(VARIANTS))
    pool = read_jsonl(TV2 / "candidates.jsonl")
    validate_candidates(pool, set(read_json(TV2 / "exclude_documents.json")))
    if len({r["document_id"] for r in pool}) != 1000 or len(pool) != 1000:
        raise ValueError("Cần 1.000 tài liệu riêng biệt")
    for r in pool:
        if (r["synthetic"] or not r["source"].startswith("https://vi.wikipedia.org/wiki/")
                or r["license"] != "CC BY-SA 3.0" or r["revision"] != WIKI or r["stratum"] != "viwiki"):
            raise ValueError(f"Sai nguồn Wikipedia: {r['id']}")
    if read_jsonl(TV2 / "calibration_manifest.jsonl") != [
        {k: row[k] for k in ("id", "document_id", "source", "split")} for row in pool
    ]:
        raise ValueError("Danh mục nguồn hiệu chuẩn không khớp")
    rates = {"calibration": edit_rates(pool)}
    for split in ("dev", "test"):
        questions = read_jsonl(TV2 / f"{split}.jsonl")
        if any(not q["link"] or q["dialect"] != "vie_Latn" for q in questions):
            raise ValueError(f"Thiếu nguồn Belebele {split}")
        rates[split + "_raw"] = edit_rates(questions)
    decisions = read_json(TV2 / "adjudication.json")
    return pool, dict(status=version["status"], active_counts=version["active_counts"],
                      common_ids=common, passage_overlap=0, edits=rates,
                      excluded_questions=len(decisions["exclude_questions"]),
                      excluded_pairs=len(decisions["exclude_pairs"]),
                      missing_pairs=len(read_json(TV2 / "missing_pairs.json")),
                      version_sha256=file_digest(TV2 / "version.json"),
                      active_sha256=file_digest(TV2 / "active_manifest.jsonl"),
                      parquet_sha256=file_digest(PARQUET))


def replay_random(prepared, cfg, refs):
    # C và R lấy mẫu độc lập với điểm FP16. Phần chuẩn của S dùng lại từ R.
    pool = [dict(row, sensitivity={}) for row in prepared]
    budget = cfg["token_budget"]
    result = {}
    for seed in cfg["seeds"]:
        clean = sample_tokens(pool, "clean", budget, seed, "clean-random/viwiki")
        mixed = sample_tokens(pool, "clean", budget // 2, seed, "shared-clean/viwiki")
        for kind in NOISE_TYPES:
            mixed.extend(sample_tokens(pool, kind, budget // 4, seed, "random/viwiki"))
        for method, entries in (("clean_random", clean), ("mixed_random", mixed)):
            name = f"{method}.seed-{seed}"
            reference = refs[name]
            counts = [sum(e["variant"] == k for e in entries) for k in VARIANTS]
            if (counts != reference["counts"] or len(entries) != reference["sequences"]
                    or len({e["id"] for e in entries}) != reference["unique_ids"]):
                raise ValueError(f"Sai số chuỗi hoặc ID so với bảng TV1: {name}")
            if method == "mixed_random" and counts[0] != refs[f"mixed_sensitive.seed-{seed}"]["counts"][0]:
                raise ValueError(f"Số chuỗi chuẩn R/S khác nhau ở seed {seed}")
            result[name] = dict(
                sequences=len(entries), unique_ids=len({e["id"] for e in entries}),
                tokens={k: sum(e["useful_tokens"] for e in entries if e["variant"] == k) for k in VARIANTS},
                input_digest=digest([(e["id"], e["variant"], e["token_ids"]) for e in entries]))
    return result


def check_awq(root, run_dir, prepared, cfg, plan, refs):
    """Đối chiếu gói TV1 đã giải nén và log thật của TV3 nếu có."""
    meta, scores = load_score_run(root / "scoring/full")
    awq = load_quant_config()
    identity = {k: v for k, v in meta.items() if k not in {
        "run_id", "status", "sessions", "synthetic_run", "scored_candidates", "scores_sha256"}}
    if (digest(identity) != meta["run_id"] or meta["synthetic_run"] or meta["config"] != cfg or digest(awq) != plan["awq_config_digest"]
            or meta["run_id"] != plan["score_run_id"] or meta["scores_sha256"] != plan["scores_sha256"]):
        raise ValueError("Sai lượt chấm FP16 hoặc cấu hình AWQ")
    indexed = {s["id"]: s for s in scores}
    if len(indexed) != len(prepared) or len(indexed) != len(scores):
        raise ValueError("Sai số lượng ID")
    for row in prepared:
        if any(indexed[row["id"]][k] != value for k, value in row.items()):
            raise ValueError(f"Sai token hoặc nguồn: {row['id']}")
    expected = build_manifests(scores, meta, token_budget=cfg["token_budget"],
                               seeds=cfg["seeds"], top_fraction=cfg["top_fraction"])
    checks = {}
    for exp in expected:
        name = f"{exp['method']}.seed-{exp['seed']}"
        manifest, records = load_and_validate_manifest(root / "selections" / (name + ".json"), awq)
        if manifest != exp or manifest["manifest_sha256"] != refs[name]["manifest_sha256"]:
            raise ValueError(f"Sai manifest {name}")
        for entry, record in zip(exp["entries"], records, strict=True):
            if (entry["token_ids"] != record["input_ids"]
                    or record["attention_mask"] != [1] * entry["useful_tokens"]):
                raise ValueError(f"Đầu vào AWQ thay đổi: {name}")
        audit = summarize_records(manifest, records)
        checks[name] = {"audit": audit, "run_id": None}
        if run_dir:
            for path in sorted((run_dir / name).rglob("run_meta.json")):
                log = read_json(path)
                if log["status"] != "complete":
                    continue
                if (log["audit"] != audit or log["manifest_sha256"] != exp["manifest_sha256"]
                        or not log["reload_verification"]["reload_verified"]
                        or any(log[k] != awq[k] for k in ("model_id", "model_revision", "quantization",
                                                          "dtype", "attn_implementation", "max_sequence_tokens"))):
                    raise ValueError(f"Log TV3 không khớp {path}")
                checks[name]["run_id"] = log["run_id"]
    return checks


def run(args):
    if args.awq_runs and not args.awq_runs.is_dir():
        raise FileNotFoundError(args.awq_runs)
    if args.awq_runs and not args.handoff:
        raise ValueError("Cần --handoff khi kiểm log TV3")
    plan = read_json(ROOT / "configs/tv1_week2.json")
    cfg = load_config(ROOT / "configs/tv1_week1.json")
    version = read_json(TV2 / "version.json")
    if cfg["model_revision"] != QWEN or version["seed"] != plan["calibration"]["noise_seed"]:
        raise ValueError("Sai phiên bản Qwen hoặc seed")
    pool, report = audit_source(version)
    review = compare_reviews(TV2)
    report["review"] = {k: review[k] for k in ("completed_by_member", "unresolved_pairs", "agreement")}
    inputs, report["behavioral"] = behavioral(ROOT / "data", version["seed"], plan["behavioral_groups_digest"])
    qwen = tokenizer(args.tokenizer)
    pairs, report["dev"], report["fp16_sources"] = dev_pairs(qwen)
    report["tokenizer_revision"] = QWEN
    report["tokenizer_sha256"] = file_digest(args.tokenizer)
    prepared = [prepare_candidate(row, qwen, cfg) for row in pool]
    references = read_json(TV2 / "week2_manifest_refs.json")
    if references["score_run_id"] != plan["calibration"]["score_run_id"] or references["status"] != "dry_run":
        raise ValueError("Sai lượt tham chiếu tuần 1")
    refs = references["runs"]
    report["random_replay"] = replay_random(prepared, cfg, refs)
    report["verified_manifests"] = {}
    if args.handoff:
        report["verified_manifests"] = check_awq(args.handoff, args.awq_runs, prepared, cfg, plan["calibration"], refs)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    save(out / "behavioral_inputs.jsonl", inputs)
    write_table(out / "dev_tir.csv", pairs)
    report["sha256"] = {name: file_digest(out / name) for name in ("dev_tir.csv", "behavioral_inputs.jsonl")}
    write_json(out / "audit.json", report)
    print(version["status"], len(pairs), "dev pairs,", len(inputs), "behavioral inputs,",
          len(report["verified_manifests"]), "verified manifests")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, default=ROOT / ".cache/raw/tokenizer.json")
    parser.add_argument("--handoff", type=Path, help="Thư mục có scoring/full và selections")
    parser.add_argument("--awq-runs", type=Path, help="Thư mục chứa các lượt AWQ chính của TV3")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/week2/tv2")
    run(parser.parse_args())
