# TV4 — Bộ đánh giá Belebele tiếng Việt

Tuần 2 đã có [30 lượt dev và phân tích ghép cặp](../docs/tv4_week2.md). [Notebook nạp lại S17](notebooks/tv4_week2_reload.ipynb) đã tái lập đủ 224 điểm trên 56 câu. [Biên bản kỹ thuật](qa/day14_protocol_freeze.md) đạt 6/6 mục. [Giao thức chung](qa/day14_team_decision.md) đã chốt. Giữ phiên bản TV2 đã phân xử ngày 27/12 và khóa test cho đến khi nhóm cho phép chạy.

Bộ mã đánh giá đọc hiểu tiếng Việt (Belebele `vie_Latn`) cho dự án **Lựa chọn dữ liệu hiệu chuẩn theo độ nhạy với lỗi gõ**, khớp trực tiếp với dữ liệu `data/tv2/` của TV2 và quy ước hash/ID cấu hình của TV1.

> [!IMPORTANT]
> **Tách biệt hai protocol**:
> - **TV1** (`vi_typo_calib/scoring.py`) chấm NLL trên `continuation` bằng văn bản thô **KHÔNG dùng chat template**.
> - **TV4** (`eval/src/scoring.py`) chấm trắc nghiệm Belebele **CÓ dùng chat template** của `Qwen2.5-Instruct` (`add_generation_prompt=True`).
>
> **Kỷ luật tập `test`**: `eval/config/eval.yaml` khóa `allow_test_eval: false`. Trong Tuần 1–2, chỉ chạy và xem kết quả trên `dev`.

---

## 1. Cấu trúc thư mục `eval/`

```text
eval/
  README.md
  config/eval.yaml                      # Cấu hình cố định: model revision, prompt, quy tắc chấm, khóa test
  src/
    tv2_integrity.py                    # Đối chiếu SHA-256 của data/tv2/ với version.json
    data_belebele.py                    # Chuẩn hóa data/tv2/{dev,test}.jsonl -> parquet/csv + split_summary + label_check_20
    prompt.py                           # Render chat template Qwen, tính prompt_hash, kiểm tra token nhãn A/B/C/D
    scoring.py                          # Log-prob nhãn A/B/C/D (đơn/đa token sum_log_prob, tích lũy float32, pad trái + position_ids)
    smoke_backend.py                    # Mô hình đồ chơi CPU chỉ để test đường ống (synthetic_run=true)
    run_eval.py                         # Runner có --resume, ghi per_item/{jsonl,csv,meta.json}, hỗ trợ FP16 & checkpoint TV3
    batch_invariance.py                 # So sánh batch 1 vs 8 và padding left vs right trên 50 câu dev
    qa_checks.py                        # Kiểm tra toàn vẹn tự động (số câu, trùng ID, variant/prompt hash, NaN, rò rỉ đoạn văn)
    bench.py                            # Đo VRAM đỉnh, TTFT, decode tok/s, số token sinh thực tế (>=20 prompt cố định, 3 lượt)
    report_week1.py                     # Tái tạo qa/*.md trực tiếp từ file kết quả trong eval/results/
    stats_bootstrap.py                  # Tuần 2+: thống kê mean/SD qua seed & paired cluster bootstrap theo passage_id (CI 95%)
    week2_quality.py                    # Tuần 2: bảng kiểm ma trận 12/30 lượt dev, kiểm chứng reload & Cổng ngày 14
    plot_results.py                     # Tuần 2+: vẽ 3 biểu đồ thử/chính kèm figure_manifest.json truy vết SHA-256
  scripts/
    build_tv4_bundle.py                 # Đóng gói dist/vi-typo-calib-tv4.zip để upload Kaggle
    eval_week2_batch.py                 # Tuần 2: chạy batch FP16 + 9 checkpoint AWQ của TV3 trên dev + reload check
  notebooks/
    tv4_week1_kaggle.ipynb              # Notebook chạy GPU Kaggle Tuần 1 (T4/P100 ~16 GB VRAM, fp16)
    tv4_week2_kaggle.ipynb              # Notebook chạy GPU Kaggle Tuần 2 (seed17 / full 9 checkpoints trên dev)
  data/
    belebele_vie.parquet                # Dữ liệu chuẩn hóa (giữ nguyên question_id & document_id của TV2)
    belebele_vie.csv
    split_summary.json                  # Số đoạn/câu theo split và điều kiện, SHA nguồn, trạng thái review
  results/
    per_item/                           # Kết quả lịch sử trước khi lọc
    current/per_item/                   # Kết quả chạy mới với dữ liệu đã lọc
    diagnostics/                        # JSON kết quả batch_invariance và qa_checks
    bench/                              # Mẫu đo VRAM/độ trễ (.json và .md)
  qa/
    tv2_data_integrity.md               # Kết quả kiểm tra SHA-256 data/tv2/
    label_check_20.csv                  # 20 câu dev lấy mẫu seed=42 để người kiểm tự điền kết luận
    label_token_check.md                # Bảng mã hóa nhãn A/B/C/D + top-5 token sau generation prompt
    batch_invariance.md                 # Độ lệch giữa batch 1 vs 8 và left vs right padding
    fp16_dev_sanity.md                  # Accuracy FP16 trên dev, phân bố pred/gold, checklist debug
    cross_check_log.md                  # Các điểm cần đối chiếu với TV1/TV2/TV3
    week1_acceptance.md                 # Checklist nghiệm thu cuối Tuần 1 (Ngày 7)
```

---

## 2. Phụ thuộc môi trường

- **Cục bộ (CPU — chuẩn hóa dữ liệu, test logic/smoke, tổng hợp báo cáo)**:
  - Python `>=3.10` (máy cục bộ dùng `Python 3.13.7`)
  - `torch`, `pandas`, `pyarrow`, `PyYAML`
- **Kaggle GPU (chạy thật FP16 `Qwen2.5-1.5B-Instruct` & checkpoint 4-bit thử của TV3)**:
  - GPU `>=16 GB VRAM` (T4 / P100), dùng `float16` (không dùng `bf16` trên T4)
  - Giữ PyTorch CUDA sẵn có của Kaggle; cài `transformers==4.57.1` (khớp `requirements-kaggle.txt`) và gói backend lượng tử hóa của TV3 khi nạp checkpoint 4-bit.

---

## 3. Quy tắc chấm & ánh xạ dữ liệu

- **Ánh xạ TV2 $\to$ TV4**: `item_id = question_id`, `passage_id = document_id` (không tự sinh ID khác), `passage = flores_passage`, `choice_A..D = mc_answer1..4`, `answer = {"1":"A","2":"B","3":"C","4":"D"}[correct_answer_num]`.
- **Số câu sau [phân xử tuần 2](../docs/tv2_week2.md)** theo thứ tự chuẩn, bỏ dấu, đảo ký tự
  - Dev có 98 đoạn và 177 / 177 / 175 câu.
  - Test có 389 đoạn và 711 / 709 / 703 câu. Chưa mở khóa chấm test.
- **Chấm log-prob**:
  - Prompt cố định trong `eval/config/eval.yaml` (`prompt_hash`: `2b98245bfc0132df6f332873a088ed49d2c5884ee4757d9c2ba97e5d05a1975d`).
  - Tính `log_softmax(logits.float(), dim=-1)` tại vị trí ngay sau `<|im_start|>assistant\n`.
  - Nếu nhãn nhiều token: áp dụng đồng nhất quy tắc `sum_log_prob` cho cả 4 nhãn.
  - Chọn `pred = argmax(logp_A..D)`, lưu đủ 4 điểm và cờ `truncated`, `n_prompt_tokens`.
- **FP16**: chỉ chạy **một bộ tham chiếu chung** (`seed=0`) cho cả nhóm.

---

## 4. Lệnh tái lập từng bước

### A. Chạy cục bộ (Windows PowerShell, dùng Python 3.13)

```powershell
$PY = "C:\Users\chien\AppData\Local\Programs\Python\Python313\python.exe"

# 1. Kiểm tra toàn vẹn SHA-256 dữ liệu TV2
& $PY eval/src/tv2_integrity.py

# 2. Chuẩn hóa Belebele và xuất 20 câu kiểm nhãn thủ công (dev, seed=42)
& $PY eval/src/data_belebele.py

# 3. Kiểm tra prompt_hash cố định
& $PY eval/src/prompt.py

# 4. Chạy toàn bộ test (TV1 + TV2 + TV4)
& $PY -m unittest discover -s tests -v

# 5. Đóng gói bundle ZIP để tải lên Kaggle
& $PY eval/scripts/build_tv4_bundle.py
```

### B. Chạy thật trên Kaggle GPU (T4 / P100)

1. Upload `dist/vi-typo-calib-tv4.zip` dưới dạng Kaggle Dataset.
2. Import `eval/notebooks/tv4_week1_kaggle.ipynb`, bật GPU + Internet, chạy lần lượt các ô.
3. Nếu đã có checkpoint 4-bit thử của TV3, điền `TRIAL_4BIT_CHECKPOINT` trong ô cấu hình rồi chạy tiếp ô tùy chọn.
4. Tải `/kaggle/working/tv4_week1_outputs.zip`, giải nén vào thư mục gốc dự án rồi chạy lại cục bộ:

```powershell
& $PY eval/src/qa_checks.py --split dev
& $PY eval/src/report_week1.py
```

### C. Lệnh CLI chạy từng thành phần (trên máy/Kaggle có GPU)

```bash
# Kiểm tra token nhãn + dò top-5 token thực tế trên dev
python eval/src/prompt.py --inspect-labels --probe-model --out eval/qa/label_token_check.md

# Chạy FP16 trên dev (3 điều kiện, có --resume)
python eval/src/run_eval.py --config_id fp16 --seed 0 --condition clean --split dev --resume
python eval/src/run_eval.py --config_id fp16 --seed 0 --condition strip_diacritics --split dev --resume
python eval/src/run_eval.py --config_id fp16 --seed 0 --condition swap_adjacent --split dev --resume

# Kiểm tra batch invariance (50 câu dev, batch 1 vs 8, left vs right)
python eval/src/batch_invariance.py --config_id fp16

# Đo mẫu VRAM / TTFT / tốc độ sinh (20 prompt dev cố định, warm-up 3, 3 lượt)
python eval/src/bench.py --config_id fp16

# Chạy checkpoint 4-bit thử của TV3 (khi có đường dẫn)
python eval/src/run_eval.py --config_id clean_random --seed 17 --condition clean --split dev --checkpoint /path/to/tv3_trial --resume
python eval/src/bench.py --config_id clean_random --checkpoint /path/to/tv3_trial

# Kiểm tra QA và cập nhật báo cáo
python eval/src/qa_checks.py --split dev
python eval/src/report_week1.py
```

### D. Lệnh chạy Tuần 2 (Ngày 8–14: kiểm tra 9 checkpoint trên `dev`, Bootstrap & 3 biểu đồ thử)

```bash
# Trên Kaggle GPU (khi đã có thư mục checkpoint của TV3):
python eval/scripts/eval_week2_batch.py --quant-dir /kaggle/input/tv3-week2-runs --stage seed17 --refresh-fp16
python eval/scripts/eval_week2_batch.py --quant-dir /kaggle/input/tv3-week2-runs --stage full --refresh-fp16

# Trên máy cục bộ (CPU — kiểm tra chất lượng, Cổng ngày 14, bootstrap CI 95% và vẽ 3 biểu đồ thử):
python eval/src/week2_quality.py --stage full
# Dùng các dự đoán FP16 lịch sử, lọc theo ID hiện hành. Bỏ --allow-historical-parquet khi đã chấm lại.
python eval/src/stats_bootstrap.py --split dev --allow-historical-parquet --qa-md eval/qa/week2_dev_bootstrap.md
python eval/src/plot_results.py
```
