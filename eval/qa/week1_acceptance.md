# Nghiệm thu Tuần 1 (Ngày 7) — TV4

> Kiểm tra sau merge **10/12/2026**: checklist dưới đây ghi lại lượt cũ, chưa phải nghiệm thu chung. Đầu vào Parquet không khớp checksum trong metadata FP16; checkpoint AWQ chưa được đánh giá; còn một nhãn cần phân xử và hai phiếu review trống. Xem [báo cáo hiện tại](../../docs/week1_audit.md). TV1 đã được sửa sang SDPA/revision chung.

- **Nhánh**: `tv4` (đã fast-forward đồng bộ đầy đủ TV1 + TV2 tại commit `2d7fefa`)
- **Mô hình tham chiếu**: `Qwen/Qwen2.5-1.5B-Instruct` (`989aa7980e4cf806f80c7fef2b1adb7bc71aa306`), `float16 + sdpa` trên Kaggle **Tesla T4** (`torch 2.11.0+cu130`, `transformers 4.57.1`)
- **Prompt hash cố định**: `2b98245bfc0132df6f332873a088ed49d2c5884ee4757d9c2ba97e5d05a1975d`
- **Bản dữ liệu TV2 đang dùng**: `official_tv2_v1_pending_review` (`version.json` SHA-256 kiểm khớp 10/10 file)

---

## 1. Mục đã hoàn thành (kèm kết quả thật)

- [x] **Đồng bộ nhánh `tv4` với TV1 & TV2**: `git merge --ff-only origin/tv2` thành công (`591da24..2d7fefa`), không sửa file gốc của TV1/TV2.
- [x] **Kiểm tra toàn vẹn SHA-256 dữ liệu TV2** (`eval/qa/tv2_data_integrity.md`): **10/10 file khớp** `data/tv2/version.json`.
- [x] **Chuẩn hóa Belebele theo đúng schema TV2** (`eval/data/belebele_vie.{parquet,csv}`, `split_summary.json`):
  - `dev`: **98 đoạn văn**, `clean` = **180**, `strip_diacritics` = **180**, `swap_adjacent` = **178** (2 câu thiếu khớp `missing_pairs.json`).
  - `test`: **390 đoạn văn**, `clean` = **720**, `strip_diacritics` = **720**, `swap_adjacent` = **712**; `document_id` dev/test giao nhau rỗng; nội dung `test` không được xem hay chấm (`allow_test_eval: false`).
- [x] **Kiểm tra nhãn thủ công 20 câu DEV** (`eval/qa/label_check_20.csv`, `seed=42`): người kiểm đã điền đủ **20/20 câu** (**19 `đúng`**, **1 `sai`**), xác nhận ánh xạ `1..4` $\to$ `A..D` không bị lệch cột/chỉ số.
- [x] **Kiểm tra tokenizer & token dự đoán thực tế** (`eval/qa/label_token_check.md`):
  - `'A'..'D'` (không khoảng trắng đầu) là đơn token `[32, 33, 34, 35]`; `' A'..' D'` là đơn token `[362, 425, 356, 422]`.
  - Dò top-5 token thực tế sau `<|im_start|>assistant\n` trên 8 câu `dev`: **8/8 câu** dự đoán top-1 là đúng 1 trong 4 nhãn không khoảng trắng đầu (`'A'..'D'`), chốt giữ `label_prefix: ""`.
- [x] **Chạy FP16 `Qwen/Qwen2.5-1.5B-Instruct` trên DEV thật** (`eval/results/per_item/fp16__seed-0__*__dev.*`, `eval/qa/fp16_dev_sanity.md`):
  - `clean` (180 câu): **71.67%** (+46.67pp trên mức ngẫu nhiên 25%), `0` câu bị cắt, Peak VRAM `3252.1 MB`, `10.71s`.
  - `strip_diacritics` (180 câu): **68.89%** (+43.89pp), `0` câu bị cắt, Peak VRAM `3252.6 MB`, `11.03s`.
  - `swap_adjacent` (178 câu): **72.47%** (+47.47pp), `0` câu bị cắt, Peak VRAM `3256.1 MB`, `11.25s`.
  - Phân bố nhãn dự đoán cân bằng (`clean`: A=52, B=42, C=34, D=52) $\to$ **chốt giữ bản `1.5B`**, không cần nâng sang `3B`.
- [x] **Kiểm tra độc lập batch & padding trên 50 câu DEV** (`eval/qa/batch_invariance.md`):
  - Batch `1` vs `8` (`left` padding, `float16`): `max |Δlogp| = 7.736e-02`, `mean = 1.295e-02`, **`0/50` câu đổi nhãn**.
  - Padding `left` vs `right` (`batch 8`): `max |Δlogp| = 9.288e-02`, `mean = 1.038e-02`, **`0/50` câu đổi nhãn**.
- [x] **Đo mẫu VRAM & độ trễ FP16** (`eval/results/bench/bench__fp16.{json,md}`, 20 prompt dev cố định, warm-up 3, 3 lượt, Tesla T4):
  - VRAM sau nạp: `2945.3 MB`; Peak allocated / reserved: **`3018.8 MB / 3214.0 MB`**.
  - `natural` (`max_new=16`): TTFT TB **`67.79–67.87 ms`**, sinh thực tế **`2.00` token/prompt** (1 chữ cái + EOS).
  - `forced` (`min_new=max_new=64`): TTFT TB **`68.57–70.36 ms`**, tốc độ decode **`16.84–16.94 tok/s`** (`1280` token/lượt).
- [x] **Kiểm tra QA tự động (`qa_checks.py --split dev`)**: **`56/56` kiểm tra PASS (`ok: true`, `0` lỗi)** trên 3 lượt FP16 thật.
- [x] **Bộ kiểm thử tự động (`unittest`)**: **33 tests — OK (skipped=1)** trên máy cục bộ (TV1 + TV2 + TV4); trên Kaggle pass `test_qwen_integration`, 2/2 TV2, 13/13 TV4.
- [x] **Tài liệu tái lập & gói Kaggle**: `eval/README.md`, `eval/notebooks/tv4_week1_kaggle.ipynb`, `eval/scripts/build_tv4_bundle.py`, `eval/qa/cross_check_log.md`.

---

## 2. Mục còn thiếu

- [ ] **Tích hợp & chấm thử checkpoint 4-bit AWQ của TV3 trên DEV**, so sánh nhanh FP16 vs 4-bit thử qua `qa_checks.py` và chạy `bench.py` cho bản 4-bit: **`TODO: chờ TV3 bàn giao checkpoint thử`** (mã nạp và ô chạy trong notebook Kaggle đã sẵn sàng).

---

## 3. Checklist "kiểm tra kết quả câu hỏi" cho buổi nghiệm thu Ngày 7

- [x] Đường ống `data/tv2/dev.jsonl` $\to$ `belebele_vie.parquet` $\to$ `prompt.py` $\to$ `scoring.py` $\to$ `run_eval.py` $\to$ `qa_checks.py` chạy thông suốt trên dữ liệu thật + Qwen2.5-1.5B-Instruct FP16.
- [x] `qa_checks.py --split dev` đạt **`ok: true` (56/56 PASS)** cho cả 3 điều kiện (`180 / 180 / 178`), không trùng `item_id`, không `NaN`/`Inf`, không rò rỉ `document_id` dev/test, `0` câu bị cắt.
- [x] Accuracy FP16 trên `dev` cao hơn rõ rệt mức 25% (`71.67%` / `68.89%` / `72.47%`), phân bố nhãn dự đoán cân bằng, `8/8` câu dò dự đoán đúng nhãn không khoảng trắng đầu.
- [x] Kiểm tra nhãn thủ công `label_check_20.csv`: `19/20` đúng, không lỗi ánh xạ nhãn.
- [ ] So sánh chéo FP16 vs checkpoint 4-bit thử trên `dev` (`TODO: chờ TV3`).

---

## 4. Rủi ro & phát hiện kỹ thuật quan trọng

1. **Lỗi tràn `NaN` với `fp16 + eager` trên Tesla T4 (đã phát hiện & khắc phục)**: thực nghiệm trên Kaggle Tesla T4 (`torch 2.11.0+cu130`, `transformers 4.57.1`) cho thấy `Qwen2.5-1.5B-Instruct` với `float16 + attn_implementation="eager"` sinh toàn bộ `NaN` logits; đổi sang `attn_implementation="sdpa"` cho kết quả hữu hạn và khớp `fp32`. Đã ghi vào `cross_check_log.md` để cảnh báo TV1 (`vi_typo_calib/models.py` đang dùng `eager`) và TV3.
2. **Dữ liệu TV2 chưa đóng băng** (`pending_independent_review`): sau khi TV1+TV2 hoàn tất rà nghĩa 100 cặp, nếu có câu bị loại/sửa thì TV4 chạy lại 3 lượt FP16 `dev` (~33 giây tổng trên T4).
3. **Chậm checkpoint thử của TV3 / thư viện nạp AWQ**: cần TV3 chốt tên & phiên bản gói nạp checkpoint (`llmcompressor`/`compressed-tensors` hoặc `autoawq`) để chạy đúng trên cùng môi trường Kaggle.

---

## 5. Việc cần từ TV1, TV2, TV3

- **TV1**: (1) Lưu ý lỗi `fp16 + eager` sinh `NaN` trên Tesla T4 trong `vi_typo_calib/models.py` (nên kiểm tra chuyển sang `sdpa`); (2) xác nhận dùng chung commit SHA `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` và bộ tên cấu hình `clean_random / mixed_random / mixed_sensitive`; (3) cùng TV2 hoàn tất `review_tv1.csv`.
- **TV2**: Hoàn tất rà nghĩa 100 cặp (`review_tv2.csv` + `adjudication`) và phát hành bản dữ liệu đóng băng trước Tuần 2.
- **TV3**: Bàn giao **checkpoint 4-bit AWQ thử** (đã nạp lại thành công) cùng phiên bản thư viện nạp checkpoint để TV4 chạy nốt lượt 4-bit thử trên `dev` và `bench.py`.
