"""Generate Week 1 QA markdown reports directly from saved evaluation artifacts.

Every number is traced to files under eval/results/. When real GPU outputs are not present yet,
writes explicit TODO placeholders without fabricating any numbers.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.src.data_belebele import CONDITIONS  # noqa: E402
from eval.src.prompt import LABELS, compute_prompt_hash, load_config  # noqa: E402


def render_fp16_sanity(results_dir: Path, cfg: dict) -> str:
    phash = compute_prompt_hash(cfg)
    ref_seed = cfg["evaluation"]["fp16_reference_seed"]
    min_acc = cfg["evaluation"]["sanity_min_accuracy"]
    found = {}
    for cond in CONDITIONS:
        meta_path = results_dir / f"fp16__seed-{ref_seed}__{cond}__dev.meta.json"
        jsonl_path = results_dir / f"fp16__seed-{ref_seed}__{cond}__dev.jsonl"
        if meta_path.exists() and jsonl_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("status") == "complete" and not meta.get("synthetic_run"):
                rows = [json.loads(l) for l in jsonl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
                found[cond] = (meta, pd.DataFrame(rows))

    summary = json.loads((ROOT / cfg["data"]["summary"]).read_text(encoding="utf-8"))
    counts = summary["dev"]["n_items_by_condition"]
    status = next(iter(found.values()))[0]["split_status"] if found else summary["split_status"]
    lines = [
        "# Sanity Check FP16 trên tập DEV\n\n",
        f"- Model: `{cfg['model']['model_id']}` (`{cfg['model']['revision']}`)\n",
        f"- `prompt_hash`: `{phash}`\n",
        f"- Bản dữ liệu TV2 dùng để tính điểm là `{status}`.\n",
        f"- Ngưỡng kiểm tra (> ngẫu nhiên 25%): `{min_acc:.0%}`\n\n",
    ]
    if not found:
        lines.extend([
            "> **Trạng thái**: `TODO: chờ chạy FP16 trên Kaggle GPU (T4/P100)` bằng `eval/notebooks/tv4_week1_kaggle.ipynb`.\n"
            "> Chưa có số liệu thật; sau khi tải `tv4_week1_outputs.zip` về `eval/results/`, chạy `python eval/src/report_week1.py`.\n\n",
            "## Kết quả từng điều kiện trên DEV\n\n",
            "| Điều kiện | Số câu | Accuracy | Ngẫu nhiên | Số câu bị cắt | Trạng thái |\n",
            "| --- | ---: | ---: | ---: | ---: | --- |\n",
            *(f"| `{c}` | {counts[c]} | TODO | 25.00% | TODO | Chờ Kaggle |\n" for c in CONDITIONS),
        ])
    else:
        any_meta = next(iter(found.values()))[0]
        derived = any_meta.get("record_type") == "dev_subset_without_new_inference"
        if derived:
            lines.append("Kết quả lọc từ lượt Kaggle trước. Không đo lại thời gian hoặc VRAM.\n\n")
        lines.extend([
            "" if derived else f"- GPU: `{any_meta.get('gpu')}`, dtype `{any_meta.get('dtype')}`, padding `{any_meta.get('padding_side')}`, batch `{any_meta.get('batch_size')}`\n\n",
            "## Kết quả từng điều kiện trên DEV\n\n",
            "| Điều kiện | Số câu | Accuracy | Hơn 25% | Số câu bị cắt | Peak VRAM (MB) | Thời gian (s) |\n",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n",
        ])
        low_flag = False
        for cond in CONDITIONS:
            if cond not in found:
                lines.append(f"| `{cond}` | TODO | TODO | TODO | TODO | TODO | TODO |\n")
                continue
            m, df = found[cond]
            acc = float(df["correct"].mean())
            if acc < min_acc:
                low_flag = True
            lines.append(
                f"| `{cond}` | {len(df)} | {acc*100:.2f}% | {(acc-0.25)*100:+.2f}pp | "
                f"{int(df['truncated'].sum())} | {m.get('peak_vram_allocated_mb', '—')} | {m.get('elapsed_seconds', '—')} |\n"
            )
        lines.append("\n## Phân bố nhãn dự đoán vs nhãn chuẩn (DEV)\n\n")
        for cond in CONDITIONS:
            if cond not in found:
                continue
            _, df = found[cond]
            lines.append(f"### Điều kiện `{cond}` (n={len(df)})\n\n| Nhãn | Dự đoán (pred) | Chuẩn (answer) |\n| --- | ---: | ---: |\n")
            for lab in LABELS:
                lines.append(f"| {lab} | {int((df['pred']==lab).sum())} | {int((df['answer']==lab).sum())} |\n")
            lines.append("\n")
        if low_flag:
            lines.append("> **CẢNH BÁO**: Accuracy trên dev gần mức ngẫu nhiên (25%). Thực hiện kiểm tra (a)-(e) bên dưới; nếu vẫn thấp, báo TV3 cân nhắc bản 3B trước ngày 5.\n\n")

    lines.extend([
        "## Quy trình debug nếu accuracy gần 25% (CHỈ trên DEV, tuyệt đối không xem TEST)\n\n",
        "1. `(a)` Kiểm tra chat template / `add_generation_prompt=True` (`eval/src/prompt.py`).\n",
        "2. `(b)` Kiểm tra token nhãn A/B/C/D có khoảng trắng đầu hay không (`eval/qa/label_token_check.md`).\n",
        "3. `(c)` Kiểm tra ánh xạ `correct_answer_num` (1–4) sang A–D (`eval/src/data_belebele.py`).\n",
        "4. `(d)` Kiểm tra `truncated` / `max_input_tokens`.\n",
        "5. `(e)` Kiểm tra phân bố `pred` có bị lệch về một nhãn duy nhất không.\n",
        "6. Nếu vẫn thấp sau khi sửa (a)–(e): thông báo **TV3** cân nhắc `Qwen2.5-3B-Instruct` và ghi hạn chế.\n",
    ])
    return "".join(lines)


def render_batch_invariance(diag_dir: Path, cfg: dict) -> str:
    path = diag_dir / "batch_invariance__fp16.json"
    phash = compute_prompt_hash(cfg)
    lines = [
        "# Kiểm tra tính độc lập theo Batch Size & Padding\n\n",
        f"- Model: `{cfg['model']['model_id']}` (`{cfg['model']['revision']}`)\n",
        f"- `prompt_hash`: `{phash}`\n\n",
    ]
    if not path.exists():
        lines.extend([
            "> **Trạng thái**: `TODO: chờ chạy batch_invariance.py trên Kaggle GPU (T4/P100)`.\n\n",
            "| Phép so sánh | Số câu DEV | Padding | Dtype | max \\|Δ logp\\| | mean \\|Δ logp\\| | Số câu đổi nhãn |\n",
            "| --- | ---: | --- | --- | ---: | ---: | ---: |\n",
            "| batch 1 vs 8 | 50 | `left` | `float16` | TODO | TODO | TODO |\n",
            "| padding `left` vs `right` (batch 8) | 50 | `left` vs `right` | `float16` | TODO | TODO | TODO |\n\n",
            "Lệnh chạy thật trên Kaggle:\n```bash\npython eval/src/batch_invariance.py --config_id fp16\n```\n",
        ])
        return "".join(lines)

    d = json.loads(path.read_text(encoding="utf-8"))
    b18 = d["batch_1_vs_8_left"]
    lr = d["left_vs_right_padding_batch8"]
    lines.extend([
        f"- GPU: `{d.get('gpu')}`, dtype `{d.get('dtype')}`, torch `{d.get('torch')}`, `synthetic_run={d.get('synthetic_run')}`\n",
        f"- Nguồn: `{path.relative_to(ROOT).as_posix()}`\n\n",
        "| Phép so sánh | Số câu DEV | Padding | Dtype | max \\|Δ logp\\| | mean \\|Δ logp\\| | Số câu đổi nhãn |\n",
        "| --- | ---: | --- | --- | ---: | ---: | ---: |\n",
        f"| batch {d['batch_sizes'][0]} vs {d['batch_sizes'][1]} | {b18['n_items']} | `{d['padding_side_main']}` | `{d['dtype']}` | `{b18['max_abs_dlogp']:.3e}` | `{b18['mean_abs_dlogp']:.3e}` | {b18['pred_changed']}/{b18['n_items']} |\n",
        f"| padding `left` vs `right` (batch {d['batch_sizes'][1]}) | {lr['n_items']} | `left` vs `right` | `{d['dtype']}` | `{lr['max_abs_dlogp']:.3e}` | `{lr['mean_abs_dlogp']:.3e}` | {lr['pred_changed']}/{lr['n_items']} |\n",
    ])
    return "".join(lines)


def ensure_label_token_placeholder(qa_dir: Path, cfg: dict) -> None:
    target = qa_dir / "label_token_check.md"
    if target.exists() and "TODO: chờ chạy Kaggle" not in target.read_text(encoding="utf-8"):
        return  # keep real report generated by prompt.py --inspect-labels
    md = (
        "# Kiểm tra token nhãn A/B/C/D\n\n"
        f"- Model: `{cfg['model']['model_id']}`, revision `{cfg['model']['revision']}`\n"
        f"- `prompt_hash`: `{compute_prompt_hash(cfg)}`\n"
        f"- `label_prefix` hiện tại trong `eval.yaml`: `{cfg['scoring']['label_prefix']!r}`\n"
        f"- Trạng thái: **`TODO: chờ chạy Kaggle`** (máy cục bộ chưa có `transformers`/`tokenizers` và `.cache/raw/tokenizer.json`).\n\n"
        "| Biến thể | Chuỗi | Nhãn | Số token | Đơn/đa | Token ID | Token |\n"
        "| --- | --- | --- | ---: | --- | --- | --- |\n"
        "| không khoảng trắng đầu | `'A'..'D'` | A–D | TODO | TODO | TODO | TODO |\n"
        "| có khoảng trắng đầu | `' A'..' D'` | A–D | TODO | TODO | TODO | TODO |\n\n"
        "Lệnh sinh bảng thật từ code (trên Kaggle GPU):\n```bash\n"
        "python eval/src/prompt.py --inspect-labels --probe-model --out eval/qa/label_token_check.md\n```\n"
    )
    target.write_text(md, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Rebuild Week 1 QA markdown reports from saved results.")
    ap.add_argument("--config", default=str(ROOT / "eval" / "config" / "eval.yaml"))
    ap.add_argument("--results-dir", default=None)
    ap.add_argument("--diag-dir", default=str(ROOT / "eval" / "results" / "diagnostics"))
    ap.add_argument("--qa-dir", default=None)
    ap.add_argument("--dataset", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    res_dir = Path(args.results_dir or ROOT / cfg["paths"]["per_item"])
    diag_dir = Path(args.diag_dir)
    qa_dir = Path(args.qa_dir or ROOT / cfg["paths"]["qa"])
    if any(res_dir.glob("*.meta.json")):
        from eval.src.qa_checks import run
        checked = run(res_dir, Path(args.dataset or ROOT / cfg["data"]["parquet"]), cfg, "dev")
        if not checked["ok"]:
            failed = [c["check"] for c in checked["checks"] if not c["ok"]]
            raise ValueError(f"Refusing to publish a passing report from invalid evidence: {failed}")
    qa_dir.mkdir(parents=True, exist_ok=True)

    (qa_dir / "fp16_dev_sanity.md").write_text(render_fp16_sanity(res_dir, cfg), encoding="utf-8")
    (qa_dir / "batch_invariance.md").write_text(render_batch_invariance(diag_dir, cfg), encoding="utf-8")
    ensure_label_token_placeholder(qa_dir, cfg)
    print(json.dumps({
        "wrote": [
            str(qa_dir / "fp16_dev_sanity.md"),
            str(qa_dir / "batch_invariance.md"),
            str(qa_dir / "label_token_check.md"),
        ]
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
