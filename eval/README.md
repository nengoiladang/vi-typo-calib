# TV4 — Bộ đánh giá Belebele tiếng Việt

**Tuần 3.** [Báo cáo đánh giá trên dev](../docs/tv4_week3.md) · [Các phiên Kaggle và bàn giao](#tv4-week3) · [Nội dung slide 8–11](../docs/tv4_slides_8_11.md)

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
    stats_bootstrap.py                  # Thống kê mean/SD qua seed & paired cluster bootstrap theo passage_id (CI 95%)
    paired_metrics.py                   # Công thức CT09–CT10 (biên nhãn đúng, H1a/H1b Spearman, H2, G, B_T)
    week2_quality.py                    # Bảng kiểm ma trận 12/30 lượt dev, kiểm chứng reload & Cổng ngày 14
    plot_results.py                     # Vẽ 3 biểu đồ (dev/test) kèm figure_manifest.json truy vết SHA-256
    behavioral.py                       # Tuần 3: chấm độc lập 20 nhóm câu hành vi INV/DIR (80 đầu vào, tách khỏi G)
    week3.py                            # Tuần 3: kiểm tra preflight, checkpoint, ma trận từng đợt, replay và benchmark
  scripts/
    build_tv4_bundle.py                 # Đóng gói ZIP đầu vào cho Kaggle (--week2, --reload, --week3)
    eval_week2_batch.py                 # Tuần 2: chạy batch FP16 + 9 checkpoint AWQ của TV3 trên dev + reload check
    review_tv3.py                       # Tuần 2: kiểm tra và nhập báo cáo 9 checkpoint từ ZIP TV3
    reload_tv4.py                       # Tuần 2: kiểm chứng độc lập nạp lại S17 (56 câu dev)
    tv4_week3.py                        # Tuần 3: điều phối check / dev / score / benchmark / replay / report
  notebooks/
    tv4_week1_kaggle.ipynb              # Notebook chạy GPU Kaggle Tuần 1 (T4/P100 ~16 GB VRAM, fp16)
    tv4_week2_kaggle.ipynb              # Notebook chạy GPU Kaggle Tuần 2 (seed17 / full 9 checkpoints trên dev)
    tv4_week2_reload.ipynb              # Notebook kiểm chứng độc lập S17 trên Kaggle T4
    tv4_week3_kaggle.ipynb              # Notebook chạy từng đợt Tuần 3 (dev / seed17 / seed42 / seed2026 / benchmark / replay / report)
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

### D. Lệnh chạy Tuần 2 (Ngày 8–14: 30 lượt `dev`, Bootstrap & 3 biểu đồ thử)

```bash
# Kiểm tra chất lượng 30 lượt dev đã lưu, Cổng ngày 14, bootstrap CI 95% và vẽ 3 biểu đồ (CPU):
python -X utf8 eval/src/week2_quality.py --stage full --strict-exit
python -X utf8 eval/src/stats_bootstrap.py --split dev --qa-md eval/qa/week2_dev_bootstrap.md
python -X utf8 eval/src/plot_results.py --tv1-score-run eval/results/current/tv1_score_run.json --tv3-progress eval/results/current/progress_manifest.json
```

<a id="tv4-week3"></a>

### E. Tuần 3 · Chấm theo từng đợt trên Kaggle

[Báo cáo TV4](../docs/tv4_week3.md) · [Notebook Kaggle](notebooks/tv4_week3_kaggle.ipynb) · [Lệnh điều phối](scripts/tv4_week3.py) · [Kiểm tra từng lượt](src/week3.py) · [Bộ chấm INV/DIR](src/behavioral.py)

#### Chuẩn bị gói đầu vào

Từ thư mục gốc, dùng môi trường đánh giá tuần 2 có PyTorch, pandas, NumPy, PyArrow, PyYAML và Matplotlib. Chạy trên CPU, không tải trọng số.

```powershell
python -X utf8 eval/scripts/tv4_week3.py check
python -X utf8 eval/scripts/tv4_week3.py dev
python -X utf8 -m unittest discover -s tests -p "test_tv4*.py" -v
python -X utf8 eval/scripts/build_tv4_bundle.py --week3
```

- `check` đối chiếu giao thức, prompt, dữ liệu đã khóa, Parquet, thông tin chín checkpoint và 80 đầu vào phụ. Kiểm tra siêu dữ liệu này chưa chứng minh các tệp trọng số đang có trên Kaggle.
- `dev` đọc [dự đoán tuần 2](results/current/per_item/) và ghi riêng vào `outputs/week3/tv4/dev/`. Xem `stats/audit__dev.json`, `stats/rs_effects__dev.csv`, `stats/bootstrap__dev.md` và `figures/`. Không ghi đè bằng chứng gốc.
- Gói `dist/vi-typo-calib-tv4-week3.zip` chứa mã, dữ liệu đã khóa và bằng chứng dev, kèm danh sách SHA-256. Gói không chứa trọng số hay dự đoán test. Dùng gói hiện tại với `ACTION = "dev"` và `ALLOW_TEST = False`. Các thư mục `outputs/` và `dist/` nằm trong `.gitignore`.

#### Điều kiện để chuyển sang test

Chỉ thực hiện sau khi nhóm ghi quyết định tại [biên bản](qa/day14_team_decision.md). Cập nhật đồng thời `test_authorized` trong [giao thức](../configs/day14_protocol.json) và `active_split`, `allow_test_eval` trong [cấu hình](config/eval.yaml) theo quyết định. Quy trình tuần 3 yêu cầu các giá trị lần lượt là `true`, `test`, `true` cùng cờ `--allow_test` cho từng tác vụ test. Các kiểm thử hiện hành của ngày 14 và tuần 2 kiểm tra trạng thái **trước** khi mở test. Lưu bằng chứng hiện tại trước khi chuyển giai đoạn. Giữ nguyên dữ liệu TV2 và biên bản kỹ thuật.

Tạo lại ZIP từ phiên bản nhóm đã duyệt. Không sửa giao thức bên trong notebook. Dùng cùng một gói nguồn cho toàn bộ các phiên để giữ mã kiểm tra nhất quán.

#### Vận hành trên Kaggle

1. TV3 gắn ZIP đã duyệt và **Output tuần 2 có trọng số**. Mỗi checkpoint phải có `run_meta.json` cùng thư mục `checkpoint/` chứa `model.safetensors`. ZIP chỉ chứa báo cáo sẽ không đủ. Khi cùng một checkpoint xuất hiện hai lần, chỉ gắn một nguồn.
2. Bật GPU T4 cho chấm, benchmark và kiểm chứng. Cần Internet cho thư viện, tokenizer gốc và F. Notebook giữ PyTorch của máy, dùng [phiên bản thư viện TV3](../requirements-tv3-kaggle.txt) và tải tokenizer theo revision đã khóa. Trước khi chấm, chương trình đối chiếu mã SHA-256 của tokenizer và số token của 352 cặp dev với TV2.
3. Chọn đúng một `ACTION` ở ô đầu. Toàn bộ chuỗi phiên tuần 3 (`seed17`, `seed42`, `seed2026`, `benchmark`, `replay`, `report`) phải dùng **cùng một gói ZIP đã duyệt mở test** để khớp `input.sha256`. Đặt `ALLOW_TEST = True` riêng cho các tác vụ chấm test (`seed*`, `replay`, `report`); giữ `False` khi chạy `dev` hoặc `benchmark`. Chạy từ trên xuống.
4. Sau mỗi đợt chạy, lưu `tv4_week3_output.zip` và mã SHA-256. Phiên sau gắn thêm **một** bản kết quả gần nhất. ZIP tích lũy cả các đợt trước. Không dùng ZIP dev để chạy tiếp.

| ACTION | Việc thực hiện | Kết quả cần đối chiếu |
|---|---|---|
| `seed17` | TV3 vận hành F, C17, R17, S17. Chấm riêng 80 đầu vào phụ trên từng mô hình. | 12 lượt, 8.492 dự đoán chính và 320 phụ. Bảng tạm nằm ở `preview-17/`. |
| `seed42` | Nối thêm C42, R42, S42. | Lũy kế 21 lượt, 14.861 dự đoán chính, 9.884 cặp. Xem `preview-42/`. |
| `seed2026` | Nối thêm C2026, R2026, S2026. | 30 lượt, 21.230 dự đoán chính và 14.120 cặp. Chỉ lúc này mới có G đầy đủ. |
| `benchmark` | TV3 đo F, C17, R17, S17 trong cùng phiên. Dùng 20 prompt dev cố định, 3 prompt khởi động và 3 lượt đo. | Kiểm tra log của 4 mô hình, mỗi lượt ép sinh đủ 1.280 token. Giữ riêng phép đo dừng tự nhiên. |
| `replay` | TV4 mở **phiên mới** với kết quả đã có, tự nạp S17 và chấm lại cả ba điều kiện. | Đối chiếu 2.123 dự đoán, 8.492 điểm. Không đổi đáp án. Sai lệch tuyệt đối tối đa của log-xác suất không quá 0,01. |
| `report` | Kiểm lại benchmark, lượt nạp độc lập và bộ phụ. Tính lại thống kê từ từng dự đoán, dựng ba hình. | `report.json`, `stats/`, `figures/`, `behavioral/`, `bench/`, `replay/` và `per_item/`. |

**Khi bị ngắt.** Giữ lại thư mục làm việc `tv4-results/`. Nếu phiên còn hoạt động, chạy lại cùng đợt với cùng mã, dữ liệu, đường dẫn checkpoint, thư viện và batch. Bộ chấm đối chiếu danh tính, checksum và ID trước khi tiếp tục. Nếu mất phiên, khôi phục ZIP gần nhất và chạy bù đợt thiếu. Không gộp hai đợt khác phiên bản. Nếu lượt kiểm chứng bị ngắt, quay lại ZIP trước khi kiểm chứng và thực hiện lại trong phiên mới. Giữ log lỗi để xác minh.

#### Bàn giao và ghép báo cáo

- TV1 dùng `per_item/` làm đối số `--results` cho [phân tích R/S](../scripts/tv1_week3.py). Trước khi đủ ba seed, dùng `--seed17-only` hoặc `--through-seed42` tương ứng.
- TV2 dùng cùng thư mục `per_item/`. [Mã đối chiếu TV2](../scripts/tv2_week3.py) đọc trực tiếp `eval/results/stats/pairs__test.csv` và `eval/results/stats/bootstrap__test.csv`. Sau khi xác minh đúng gói, đặt hai tệp từ thư mục `stats/` vào đường dẫn đó trong bản làm việc dùng để phân tích. Giữ nguyên tệp dev. Cả TV1, TV2 và bước chạy `tv4_week3.py report` cục bộ trên CPU (khi tính TIR cho tập `test`) đều cần tokenizer gốc trong `.cache/raw/tokenizer.json`.
- TV4 dùng `rs_effects__test.csv` để kiểm tra chênh lệch trên câu chuẩn, G theo lỗi và B theo lỗi. CSV lưu tỷ lệ, nhân 100 khi trình bày bằng điểm phần trăm. Xem số lần bootstrap không xác định trong JSON. Dùng `behavioral/summary.csv` báo số nhóm đúng cả cặp trên 20 nhóm cho từng phép INV hoặc DIR. Tách riêng khỏi G. Cập nhật [nội dung slide 8–11](../docs/tv4_slides_8_11.md) và bản trình chiếu sau khi chốt số liệu test.
- Trước khi nộp, đối chiếu ID, số câu, phiên bản, nguồn hình, log GPU và kết luận giữa báo cáo và slide. Ghi tên người chạy và thời điểm từng phiên vào nhật ký của nhóm. Chưa đánh dấu hoàn thành mục nghiệm thu ngày 20 khi còn thiếu kết quả test.
