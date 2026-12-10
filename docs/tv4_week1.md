# TV4 — Bàn giao tuần 1

**Cập nhật kiểm tra sau merge 10/12/2026:** đây là báo cáo lượt Kaggle cũ. Đã khôi phục checksum của 6 file dự đoán do xuống dòng Windows; checksum Parquet đầu vào của lượt cũ vẫn không trùng file trong repo. Chưa có lượt checkpoint AWQ → đánh giá, còn một nhãn `Sai` chưa có phân xử. Không coi báo cáo cũ là nghiệm thu hoàn tất; xem [đối chiếu PLAN.md](week1_audit.md) và [hướng dẫn chạy lại](week1_kaggle.md). TV1 hiện đã chuyển sang SDPA và dùng revision chung.

Ngày cập nhật: **09/12/2026**. Phạm vi theo kế hoạch 3 tuần (chỉ Tuần 1, ngày 1–7); môi trường chạy thật: **Kaggle GPU Tesla T4** (`torch 2.11.0+cu130`, `transformers 4.57.1`), kiểm thử logic cục bộ trên Windows Python 3.13.7. Mã nguồn, cấu hình và kết quả nằm trong [eval/](../eval/README.md).

## Trạng thái và giới hạn nghiệm thu

| Đầu việc | Bàn giao | Trạng thái |
| --- | --- | --- |
| Ngày 1–3: bộ chấm Belebele tiếng Việt, chuẩn hóa theo TV2 và kiểm nhãn 20 câu | `eval/src/data_belebele.py`, `eval/data/`, `eval/qa/tv2_data_integrity.md`, `eval/qa/label_check_20.csv` | Đã hoàn thành; kiểm khớp 10/10 SHA-256 dữ liệu TV2; kiểm nhãn thủ công 20 câu `dev` (19 đúng, 1 sai) |
| Ngày 4–5: chốt prompt, kiểm tra token nhãn, chạy FP16 trên `dev`, batch invariance và sanity | `eval/config/eval.yaml`, `eval/src/{prompt,scoring,run_eval,batch_invariance}.py`, `eval/qa/{label_token_check,batch_invariance,fp16_dev_sanity}.md`, `eval/results/per_item/` | Đã chạy thật trên Kaggle Tesla T4 cho cả 3 điều kiện `dev`; accuracy >71% (`clean`), **chốt giữ 1.5B** |
| Ngày 6–7: kiểm tra QA tự động, mẫu đo VRAM/độ trễ và notebook Kaggle tái lập | `eval/src/{qa_checks,bench,report_week1}.py`, `eval/results/bench/bench__fp16.{json,md}`, `eval/notebooks/tv4_week1_kaggle.ipynb`, `tests/test_tv4_eval.py` | Đã hoàn thành cho FP16 (`qa_checks.py` 56/56 PASS, `unittest` 33 tests OK) |
| Ngày 6–7: tích hợp và chấm thử checkpoint 4-bit AWQ của TV3 | Loader `--checkpoint` và ô chạy trong notebook Kaggle đã sẵn sàng | **Chưa chạy thật: TV3 chưa bàn giao checkpoint 4-bit thử** |

Toàn bộ kết quả tuần 1 chạy trên **tập `dev`** của dữ liệu TV2 bản v1 (`status = pending_independent_review`, chưa đóng băng). Tập `test` được khóa cứng (`allow_test_eval: false` trong [eval/config/eval.yaml](../eval/config/eval.yaml)) và không xem hay chấm nội dung câu hỏi test.

## Dữ liệu đánh giá và kiểm tra toàn vẹn

TV4 đọc trực tiếp bộ Belebele tiếng Việt do TV2 bàn giao trong [data/tv2/](../data/tv2/) (đồng bộ từ nhánh `origin/tv2` qua fast-forward `2d7fefa`) và giữ nguyên toàn bộ ID của TV2: `item_id = question_id`, `passage_id = document_id`, ánh xạ `correct_answer_num` (`"1".."4"`) sang `A..D`, chuẩn hóa Unicode NFC.

- Kiểm tra toàn vẹn bằng `eval/src/tv2_integrity.py`: **10/10 file** trong `data/tv2/version.json` khớp SHA-256 ([tv2_data_integrity.md](../eval/qa/tv2_data_integrity.md)).
- Kiểm tra chia tập không rò rỉ trong `eval/src/data_belebele.py`: giao `document_id` giữa `dev` và `test` bằng rỗng; mỗi dòng khớp 1-1 với `dev_manifest.jsonl` / `test_manifest.jsonl`.

| Tập | Đoạn đọc | `clean` | `strip_diacritics` | `swap_adjacent` | Thiếu `swap_adjacent` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `dev` | 98 | 180 | 180 | 178 | 2 |
| `test` | 390 | 720 | 720 | 712 | 8 |

Mười câu thiếu `swap_adjacent` khớp chính xác với `data/tv2/missing_pairs.json` (không có từ đủ điều kiện đảo ký tự); TV4 bỏ qua ở điều kiện `swap_adjacent` thay vì tự tạo nhiễu. Khi so sánh chéo cả ba điều kiện trên `dev`, dùng cùng giao **178 `item_id`** cho mọi mô hình.

Kiểm nhãn thủ công 20 câu `dev` lấy mẫu cố định `seed=42` trong [label_check_20.csv](../eval/qa/label_check_20.csv) cho kết quả **19/20 đúng, 1 sai**, xác nhận ánh xạ đáp án và tách cột không bị lệch chỉ số.

## Giao thức chấm trắc nghiệm và prompt cố định

Giao thức đánh giá của TV4 tách biệt với giao thức chấm `continuation` không dùng chat template của TV1 ([tv1_week1.md](tv1_week1.md)):

- **Mô hình gốc và revision**: [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) ghim tại commit `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` (trùng commit tokenizer của TV2), xác minh `model.config._commit_hash` khi nạp.
- **Prompt cố định**: lưu trong [eval/config/eval.yaml](../eval/config/eval.yaml), render qua `tokenizer.apply_chat_template(..., tokenize=False, add_generation_prompt=True)` (kết thúc tại `<|im_start|>assistant\n`), `prompt_hash = 2b98245bfc0132df6f332873a088ed49d2c5884ee4757d9c2ba97e5d05a1975d` (băm JSON chuẩn bằng `vi_typo_calib.data.digest` giống TV1).
- **Kiểm tra token nhãn** ([label_token_check.md](../eval/qa/label_token_check.md)):
  - `'A'`, `'B'`, `'C'`, `'D'` (không khoảng trắng đầu) đều là **đơn token**: `[32, 33, 34, 35]`.
  - `' A'`, `' B'`, `' C'`, `' D'` (có khoảng trắng đầu) đều là đơn token: `[362, 425, 356, 422]`.
  - Dò top-5 token mà mô hình FP16 thực sự dự đoán ngay sau generation prompt trên 8 câu `dev`: **8/8 câu** có top-1 là đúng một trong 4 nhãn không khoảng trắng đầu (`'A'..'D'`), nên chốt `label_prefix = ""`.
- **Quy tắc tính điểm** (`eval/src/scoring.py`): tính `log_softmax` trên `logits` ép sang `float32` tại vị trí token cuối không phải padding của prompt; chọn $\hat{y} = \arg\max_{L \in \{A,B,C,D\}} \log P(L \mid \text{prompt})$, không sampling. Nếu nhãn có nhiều token, áp dụng đồng nhất quy tắc cộng log-prob có điều kiện (`sum_log_prob`). Dùng `padding_side = "left"` kèm `position_ids = (attention_mask.cumsum(-1) - 1).clamp_min(0)` để tránh lệch RoPE.
- **Lưu trữ bền bỉ và resume** (`eval/src/run_eval.py`): mỗi lượt `(config_id, seed, condition, split)` ghi thành bộ `.jsonl` (flush từng batch), `.csv` và `.meta.json` trong `eval/results/per_item/`; FP16 chỉ chạy **một bộ tham chiếu chung** (`seed=0`). `--resume` tự phục hồi dòng cuối bị cắt nếu phiên Kaggle ngắt đột ngột và từ chối ghép nếu thay đổi `prompt_hash`, dữ liệu hay revision.

### Phát hiện kỹ thuật trên Kaggle Tesla T4 (`fp16 + eager` sinh `NaN`)

Khi chạy kiểm thử trên Kaggle Tesla T4 (`torch 2.11.0+cu130`, `transformers 4.57.1`), `Qwen2.5-1.5B-Instruct` với `float16` và `attn_implementation="eager"` cho toàn bộ `NaN` logits (cả khi bật lẫn tắt `use_deterministic_algorithms`), trong khi `float16 + attn_implementation="sdpa"` cho kết quả hữu hạn và khớp `float32`:

| Cấu hình kiểm tra (1 câu DEV, T4) | Logits hữu hạn | Top-3 token (xác suất) |
| --- | --- | --- |
| `fp16 + eager + det` | Không (`NaN`) | `('#': nan, '"': nan, '!': nan)` |
| `fp16 + eager + nodet` | Không (`NaN`) | `('#': nan, '"': nan, '!': nan)` |
| `fp16 + sdpa + det` | Có | `('Tôi': 0.2602, 'D': 0.2562, 'X': 0.2226)` |
| `fp32 + eager + det` | Có | `('D': 0.2612, 'Tôi': 0.2583, 'X': 0.2209)` |

TV4 đã chốt `attn_implementation: "sdpa"` trong `eval/config/eval.yaml` và ghi cảnh báo sang TV1/TV3 trong [cross_check_log.md](../eval/qa/cross_check_log.md) (do `vi_typo_calib/models.py` của TV1 hiện đặt `eager`).

## Kết quả FP16 trên DEV, độc lập batch và mẫu đo tài nguyên

### Sanity check FP16 trên DEV ([fp16_dev_sanity.md](../eval/qa/fp16_dev_sanity.md))

Chạy trên Tesla T4, `float16 + sdpa`, `padding_side=left`, `batch_size=8`, không có câu nào bị cắt ngắn (`max_input_tokens=2048`):

| Điều kiện | Số câu | Accuracy | Hơn mức ngẫu nhiên (25%) | Bị cắt | Peak VRAM (MB) | Thời gian (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `clean` | 180 | **71.67%** | +46.67pp | 0 | 3252.1 | 10.71 |
| `strip_diacritics` | 180 | **68.89%** | +43.89pp | 0 | 3252.6 | 11.03 |
| `swap_adjacent` | 178 | **72.47%** | +47.47pp | 0 | 3256.1 | 11.25 |

Phân bố dự đoán trên `clean` cân bằng với nhãn chuẩn (A/B/C/D dự đoán: `52 / 42 / 34 / 52`, chuẩn: `47 / 41 / 45 / 47`), không sập về một nhãn. Mức accuracy >71% trên `dev` đủ cơ sở để **chốt giữ mô hình chính `Qwen2.5-1.5B-Instruct`** (không cần chuyển sang bản 3B dự phòng).

### Kiểm tra tính độc lập theo batch và padding ([batch_invariance.md](../eval/qa/batch_invariance.md))

Đo trên 50 câu `dev` đầu tiên (điều kiện `clean`, `float16`, Tesla T4):

| Phép so sánh | Padding | `max \|Δ logp\|` | `mean \|Δ logp\|` | Số câu đổi nhãn |
| --- | --- | ---: | ---: | ---: |
| `batch_size` 1 vs 8 | `left` | `7.736e-02` | `1.295e-02` | **0 / 50** |
| Padding `left` vs `right` (batch 8) | `left` vs `right` | `9.288e-02` | `1.038e-02` | **0 / 50** |

### Mẫu đo VRAM và độ trễ FP16 ([bench__fp16.md](../eval/results/bench/bench__fp16.md))

Đo trên 20 prompt `dev` cố định (`item_ids` lưu trong `bench__fp16.json` để TV3 dùng lại tuần 3), warm-up 3 prompt, 3 lượt đo với `torch.cuda.synchronize()` trên Tesla T4 (`vram_after_load = 2945.3 MB`, peak allocated / reserved = **3018.8 / 3214.0 MB**):

| Chế độ | TTFT trung bình (ms) | Số token sinh / prompt | Tốc độ decode (tok/s) | Throughput (tok/s) |
| --- | --- | ---: | --- | --- |
| `natural` (`max_new=16`) | 67.79 – 67.87 | 2.00 (1 chữ cái + EOS) | 16.51 – 16.84 | 15.52 – 15.72 |
| `forced` (`min_new=max_new=64`) | 68.57 – 70.36 | 64.00 | **16.84 – 16.94** | 16.79 – 16.90 |

### Kiểm tra chất lượng tự động

- `python eval/src/qa_checks.py --split dev`: **56/56 kiểm tra đạt (`ok: true`, 0 lỗi)** trên 3 lượt FP16 thật (đủ số câu 180/180/178, khớp checksum `.jsonl`, không trùng `item_id`, không `NaN`/`Inf`, khớp `argmax`, khớp `question_variant_hash` và `prompt_hash`, không rò rỉ đoạn văn dev/test, `0` câu bị cắt).
- `python -m unittest discover -s tests -v`: cục bộ **33 tests — OK** (1 skip là `test_qwen_integration` do máy cục bộ chưa cài `transformers`; 13 test TV4 trong [test_tv4_eval.py](../tests/test_tv4_eval.py) dùng mô hình đồ chơi CPU `synthetic_run=true` để kiểm logic scoring/padding/resume/khóa test/QA). Trên Kaggle đã xác nhận pass cả `test_qwen_integration`, 2/2 TV2 và 13/13 TV4.

## Chạy lại và bàn giao tiếp theo

Từ thư mục gốc của repo (chi tiết đầy đủ tại [eval/README.md](../eval/README.md)):

```powershell
# Kiểm tra toàn vẹn TV2, chuẩn hóa Belebele, chạy test và đóng gói bundle Kaggle (cục bộ)
python eval/src/tv2_integrity.py
python eval/src/data_belebele.py
python -m unittest discover -s tests -v
python eval/scripts/build_tv4_bundle.py
```

Trên Kaggle GPU (T4/P100, bật Internet): upload `dist/vi-typo-calib-tv4.zip`, import và chạy [eval/notebooks/tv4_week1_kaggle.ipynb](../eval/notebooks/tv4_week1_kaggle.ipynb), sau đó tải `tv4_week1_outputs.zip` về giải nén (không ghi đè `label_check_20.csv`) rồi chạy `python eval/src/qa_checks.py --split dev` và `python eval/src/report_week1.py`.

### Việc cần phối hợp từ các thành viên khác

- **TV1**: kiểm tra lỗi `fp16 + eager` sinh `NaN` trên Tesla T4 trong `vi_typo_calib/models.py` (cân nhắc `sdpa`); xác nhận dùng chung commit SHA `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` và bộ tên cấu hình `clean_random / mixed_random / mixed_sensitive` (xem bảng alias trong [cross_check_log.md](../eval/qa/cross_check_log.md)); cùng TV2 hoàn tất `review_tv1.csv`.
- **TV2**: hoàn tất rà nghĩa 100 cặp (`review_tv2.csv` + `adjudication`) để đóng băng phiên bản Belebele trước Tuần 2 (khi có bản đóng băng mới, TV4 chỉ cần chạy lại ~33 giây FP16 trên T4).
- **TV3**: bàn giao **checkpoint 4-bit AWQ chạy thử** (đã nạp lại thành công) cùng danh sách phiên bản thư viện nạp checkpoint để TV4 chạy kiểm thử end-to-end trên `dev` và `bench.py` (mã nạp và ô chạy trong notebook đã sẵn sàng).
