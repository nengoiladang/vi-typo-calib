"""TV2: tái lập vị trí lỗi và đối chiếu các cặp của TV4, không chạy mô hình."""
import argparse
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.src.data_belebele import nfc
from eval.src.paired_metrics import F, paired_analysis
from eval.src.prompt import load_config
from eval.src.stats_bootstrap import discover_completed_runs, draw_cluster_weights
from eval.src.week2_quality import tv3_handoffs
from scripts.tv1_week3 import (CURRENT, TV2, check_scope, question_features, read, tokenize_questions,
                               verify_inputs, verify_runs)
from scripts.tv2_week2 import audit_source, behavioral
from vi_typo_calib.data import NOISE_TYPES, VARIANTS, file_digest, read_jsonl, write_json
from vi_typo_calib.noise import strip_marks, variants
from vi_typo_calib.review import compare_reviews, review_status
from vi_typo_calib.week1 import NAMES, Qwen

STRIP = "strip_diacritics"
OUT = ROOT / "outputs/week3/tv2"


def replay(row, seed):
    """Offset tính từ 0 theo ký tự Python trên câu gốc, không phải byte/token."""
    text = row["question"]
    spans = [m.span() for m in NAMES.finditer(text)]
    noisy, meta = variants(text, row["question_id"], seed, spans)
    if noisy != row["noisy_questions"] or json.loads(json.dumps(meta)) != row["noise_metadata"]:
        raise ValueError(f"Sai biến thể hoặc vị trí sửa ở {row['question_id']}")


def audit_frozen(policy):
    version = read(TV2 / "version.json")
    for name, expected in version["sha256"].items():
        if file_digest(TV2 / name) != expected:
            raise ValueError(f"Tệp đã thay đổi sau phân xử: {name}")
    pool, audit = audit_source(version)
    status = review_status(TV2)
    review = policy["review"]
    agreement = compare_reviews(TV2)["agreement"]
    if (not status["review_complete"] or review["adjudicated"] != status["adjudicated"]
            or agreement["all"]["same"] != review["matching_decisions_before_adjudication"]):
        raise ValueError("Hai phiếu khác biên bản ngày 14")
    plan = read(ROOT / "configs/tv1_week2.json")
    inputs, groups = behavioral(ROOT / "data", version["seed"], plan["behavioral_groups_digest"])
    path = TV2 / "week2/behavioral_inputs.jsonl"
    if (file_digest(path) != policy["behavioral"]["inputs_sha256"] or inputs != read_jsonl(path)
            or len(inputs) != policy["behavioral"]["inputs"] or groups["groups"] != 20):
        raise ValueError("Bộ INV/DIR khác bản chốt")
    for cond in (*VARIANTS, "directional"):
        labels = Counter(row["answer"] for row in inputs if row["condition"] == cond)
        if labels != dict.fromkeys("ABCD", 5):
            raise ValueError(f"Nhãn chưa cân bằng ở {cond}")
    audit["behavioral"] = groups
    audit["review"] = dict(agreement=agreement, adjudicated=status["adjudicated"],
                           independent=review["historical_sheets_independent"])
    audit["release_date"] = version["release_date"]
    return audit, pool, version["seed"]


def calibration(pool, seed):
    """Chỉ đếm phần đầu, bỏ 64 token đích dùng để chấm độ nhạy."""
    tokenizer = Qwen(ROOT / ".cache/raw/tokenizer.json")
    ratios = defaultdict(list)
    for row in pool:
        prefix = row["clean_prefix"]
        noisy, meta = variants(prefix, row["id"], seed)
        if noisy != row["noisy_prefixes"] or json.loads(json.dumps(meta)) != row["noise_metadata"]:
            raise ValueError(f"Sai vị trí lỗi Wikipedia: {row['id']}")
        n = len(tokenizer.encode(prefix))
        for kind in NOISE_TYPES:
            ratios[kind].append((len(tokenizer.encode(noisy[kind])) - n) / n)
    return {kind: dict(prefixes=len(values), mean_tir=pd.Series(values).mean(),
                       median_tir=pd.Series(values).median()) for kind, values in ratios.items()}


def forms_by_spelling(texts):
    """Các cách viết quan sát được trong câu chuẩn, chưa xét ngữ cảnh."""
    forms = defaultdict(set)
    for text in texts:
        for word in re.findall(r"\w+", text.casefold()):
            if word.isalpha():
                forms[strip_marks(word)].add(word)
    return forms


def edit_table(items, split, seed):
    raw = read_jsonl(TV2 / f"{split}.jsonl")
    for row in raw:
        replay(row, seed)
    original = {row["question_id"]: row for row in raw}
    for item in items["clean"]:
        q = original[item["item_id"]]
        if item["question"] != nfc(q["question"]) or item["passage_id"] != q["document_id"]:
            raise ValueError(f"Sai câu chuẩn: {item['item_id']}")
    forms = forms_by_spelling(x["question"] for x in items["clean"])
    rows = []
    for kind in NOISE_TYPES:
        for item in items[kind]:
            key = item["item_id"]
            q = original[key]
            if item["question"] != nfc(q["noisy_questions"][kind]) or item["passage_id"] != q["document_id"]:
                raise ValueError(f"Cặp lệch nguồn: {key}/{kind}")
            for pos, old, new in sorted(q["noise_metadata"][kind]["edits"]):
                readings = sorted(forms[new]) if kind == STRIP else []
                rows.append(dict(condition=kind, item_id=key, offset=pos, original=old,
                                 replacement=new, forms=" / ".join(readings),
                                 multiple_forms=len(readings) > 1))
    edits = pd.DataFrame(rows)
    if edits.groupby(["condition", "item_id"]).ngroups != sum(len(items[k]) for k in NOISE_TYPES):
        raise ValueError("Thiếu vị trí sửa")
    return edits, original


def check_pairs(pairs, reference):
    """Đối chiếu từng cặp với bảng TV4, kể cả trường hợp sai sang sai."""
    keys = ["config_id", "seed", "condition", "item_id"]
    a, b = (frame.set_index(keys, verify_integrity=True).sort_index() for frame in (pairs, reference))
    try:
        pd.testing.assert_frame_equal(a, b, check_like=True, atol=1e-10, rtol=0)
    except AssertionError as exc:
        raise ValueError("Bảng ghép cặp khác TV4") from exc


def summarize(group):
    moves = group.transition.value_counts()
    if set(moves.index) - {"same", "correct_to_wrong", "wrong_to_correct", "wrong_to_other_wrong"}:
        raise ValueError("Loại chuyển đáp án không hợp lệ")
    return dict(pairs=len(group), passages=group.passage_id.nunique(),
                clean_correct=int((group.clean_pred == group.answer).sum()),
                noisy_correct=int((group.noisy_pred == group.answer).sum()),
                same=int(moves.get("same", 0)),
                lost=int(moves.get("correct_to_wrong", 0)),
                gained=int(moves.get("wrong_to_correct", 0)),
                other_wrong=int(moves.get("wrong_to_other_wrong", 0)),
                margin_down_same=int(((group.margin_drop > 0) & (group.transition == "same")).sum()))


def describe_fp16(fp, edits, paired):
    flags = edits.groupby(["condition", "item_id"]).multiple_forms.any()
    summary = {}
    for kind in NOISE_TYPES:
        frame = fp[fp.condition == kind].set_index("item_id", verify_integrity=True)
        stats = paired["by_error"][kind]
        modes = {"fewer": frame.tir < 0, "same": frame.tir == 0, "more": frame.tir > 0}
        result = dict(**summarize(frame), edits=int((edits.condition == kind).sum()),
                      mean_tir=frame.tir.mean(), median_tir=frame.tir.median(),
                      margin_drop=stats["H1a_margin_drop"], spearman=stats["H1b_spearman"],
                      token_count={name: summarize(frame[mask]) for name, mask in modes.items()})
        if kind == STRIP:
            mask = flags.loc[kind].loc[frame.index]
            result["multiple_forms"] = summarize(frame[mask])
            result["single_form"] = summarize(frame[~mask])
        summary[kind] = result
    return summary


def analyze(output, split="dev", allow_test=False, results=CURRENT / "per_item", stats=None):
    policy = read(ROOT / "configs/day14_protocol.json")
    cfg = load_config()
    if split == "test":
        from eval.src.week3_protocol import settings
        policy, cfg = settings(allow_test)
    check_scope(split, allow_test, cfg, policy)
    parquet = ROOT / cfg["data"]["parquet"]
    spec = verify_inputs(policy, cfg, parquet)
    audit, pool, noise_seed = audit_frozen(policy)
    seeds, fp_seed = policy["seeds"], spec["fp16_reference_seed"]
    tables, metas, items = discover_completed_runs(results, parquet, cfg, split=split)
    keys, _ = verify_runs(metas, seeds, fp_seed, tv3_handoffs(CURRENT, seeds), policy["model_id"])
    counts = {k: len(v) for k, v in items.items()}
    if counts != spec["active_counts"][split]:
        raise ValueError("Sai mẫu số so với ngày 14")
    edits, sources = edit_table(items, split, noise_seed)
    features, tokenizer = tokenize_questions(items)
    audit["calibration"] = calibration(pool, noise_seed)
    if split == "dev":
        saved, _ = question_features(split, items)
        pd.testing.assert_frame_equal(features.sort_index(), saved.sort_index(), atol=1e-12, rtol=0)

    out = output / split
    out.mkdir(parents=True, exist_ok=True)
    boot = policy["bootstrap"]
    n = len({i["passage_id"] for i in items["clean"]})
    weights = draw_cluster_weights(n, boot["n_boot"], boot["seed"])
    paired = paired_analysis({k: tables[k] for k in sorted(keys)}, items, weights, fp_seed,
                             seeds, features.tir, csv_path=out / "pairs.csv")
    pairs = pd.read_csv(out / "pairs.csv")
    stats = stats or ROOT / "eval/results/stats"
    check_pairs(pairs, pd.read_csv(stats / f"pairs__{split}.csv"))
    reference = pd.read_csv(stats / f"bootstrap__{split}.csv")
    for kind in NOISE_TYPES:
        for name in ("H1a_margin_drop", "H1b_spearman"):
            ref = reference[(reference.condition == kind) & (reference.name == name)]
            result = paired["by_error"][kind][name]
            for column, field in (("estimate", "point"), ("ci95_low", "ci95_low"), ("ci95_high", "ci95_high")):
                if not math.isclose(ref[column].item(), result[field], abs_tol=1e-10):
                    raise ValueError(f"Khác TV4: {kind}/{name}/{column}")
    rows = []
    for (method, seed, kind), group in pairs.groupby(["config_id", "seed", "condition"]):
        if len(group) != counts[kind] or group.item_id.duplicated().any():
            raise ValueError(f"Sai số cặp: {method}/{seed}/{kind}")
        rows.append(dict(config_id=method, seed=seed, condition=kind, **summarize(group)))
    pd.DataFrame(rows).to_csv(out / "transitions.csv", index=False, lineterminator="\n")
    edits.to_csv(out / "edits.csv", index=False, lineterminator="\n")
    fp = pairs[pairs.config_id == F].drop(columns="tir").join(
        features, on=["condition", "item_id"], validate="one_to_one")
    changes = fp[fp.transition != "same"].copy()
    labels = edits.assign(edit=[f"{e.offset}: {e.original}→{e.replacement}" for e in edits.itertuples()])
    detail = labels.groupby(["condition", "item_id"]).edit.agg(" | ".join)
    changes = changes.join(detail, on=["condition", "item_id"], validate="one_to_one")
    changes["link"] = [sources[key]["link"] for key in changes.item_id]
    fields = ["condition", "item_id", "edit", "clean_tokens", "noisy_tokens", "tir", "answer",
              "clean_pred", "noisy_pred", "transition", "margin_drop", "link"]
    changes[fields].to_csv(out / "changes.csv", index=False, lineterminator="\n")
    report = dict(split=split, audit=audit, replayed_questions=len(sources), tokenizer_sha256=tokenizer,
                  runs=len(keys), predictions=sum(len(tables[k]) for k in keys), pairs=len(pairs),
                  fp16=describe_fp16(fp, edits, paired))
    write_json(out / "summary.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--allow_test", action="store_true")
    parser.add_argument("--results", type=Path, default=CURRENT / "per_item")
    parser.add_argument("--stats", type=Path, help="Directory with the matching pairs and bootstrap CSVs")
    args = parser.parse_args()
    result = analyze(OUT, args.split, args.allow_test, args.results, args.stats)
    print(f"{args.split}: {result['runs']} lượt, {result['pairs']} cặp. Xem {OUT / args.split}")
