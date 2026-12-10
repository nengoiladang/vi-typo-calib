# TV3 — Môi trường, Lượng tử hóa AWQ W4A16 & Điều phối GPU

Tài liệu hướng dẫn cho Thành viên 3 (TV3), thiết kế để **toàn bộ phần GPU chạy trên Kaggle (T4 / P100 ~16 GB VRAM)** — máy cá nhân không cần GPU mạnh.

**Kiểm tra sau merge 10/12/2026:** báo cáo chạy thử bên dưới là thông tin bàn giao trước đây; repo chưa chứa checkpoint, `run_meta.json` và dự đoán từ checkpoint để xác minh. Recipe, kiểm tra checkpoint và resume đã được sửa; cần chạy lại [notebook chung](../notebooks/week1_acceptance_kaggle.ipynb). Chi tiết ở [báo cáo nghiệm thu](week1_audit.md).

## 1. Cấu trúc mã TV3 (`quant/`)

- `quant/config/awq_w4a16.json`: Cấu hình cố định (`Qwen/Qwen2.5-1.5B-Instruct` tại commit SHA `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, `dtype=bfloat16`, `attn_implementation=sdpa`, `scheme=W4A16`, `group_size=128`, `ignore=["lm_head"]`).
  - Lưu ý từ chạy thử trên Kaggle Tesla T4 (`torch 2.11.0+cu130`, `transformers 4.57.1`, `llmcompressor 0.11.0`, `compressed-tensors 0.16.0`): `float16` gây tràn `NaN` trong bước tìm scale AWQ (`_compute_best_scale`), nên chốt `dtype=bfloat16` (theo đúng dtype gốc của Qwen2.5-1.5B-Instruct) kết hợp `attn_implementation=sdpa`.
- `quant/manifest_adapter.py`: Đọc và kiểm tra manifest `<method>.seed-<seed>.json` từ TV1 (`manifest_sha256`, `max_sequence_tokens <= 512`, `token_budget == 65536`, từ chối `synthetic_run=true` và `trial_run=true` khi chạy chính). Dùng **trực tiếp `token_ids`**, không decode/tokenize lại, không thêm chat template/BOS/EOS, và `attention_mask=0` cho padding.
- `quant/trial_manifest.py`: Tạo manifest chạy thử 8–16 chuỗi cho Tuần 1 (từ `data/tv2/pilot20.jsonl` nếu có, hoặc 16 đoạn tiếng Việt tích hợp sẵn) bằng đúng tokenizer Qwen đã chốt.
- `quant/awq_runner.py`: Chạy AWQ W4A16 qua `llmcompressor.oneshot(..., shuffle_calibration_samples=False, concatenate_data=False)`, lưu checkpoint nén (`save_compressed=True`), rồi **nạp lại checkpoint** bằng đúng đường dẫn `AutoModelForCausalLM.from_pretrained(..., torch_dtype="auto")` của TV4 để kiểm tra logits hữu hạn và sinh thử văn bản tiếng Việt.
- `quant/batch_runner.py`: Điều phối 9 lượt Tuần 2 (`seed 17` trước, rồi `42`, `2026`), ghi `progress_manifest.json` sau mỗi lượt, hỗ trợ `--resume` khi hết phiên Kaggle và ước lượng tổng giờ GPU (+25% dự phòng).
- `quant/bench.py`: Đo VRAM sau nạp, peak VRAM allocated/reserved, TTFT, tốc độ decode (tok/s) và số token sinh thực tế trên >= 20 prompt cố định (3 warm-up, 3 lượt đo).

## 2. Kiểm tra cục bộ trên máy không có GPU

Trên máy cá nhân dùng Python >= 3.10, PyTorch CPU và `requirements-kaggle.txt` cho bộ kiểm tra; không chạy lượng tử hóa hoặc mô hình thật ở local:

```powershell
# 1. Chạy unit test phần TV3 (và toàn bộ bộ test khi đủ thư viện)
python -m unittest discover -s tests -p "test_tv3_quant.py" -v
python -m unittest discover -s tests -p "test_selection.py" -v

# 2. Kiểm tra đọc manifest & dry-run adapter trên ví dụ có sẵn
python -m quant validate-manifest --manifest examples/smoke_results/selections/clean_random.seed-17.json --allow-synthetic
python -m quant quantize --manifest examples/smoke_results/selections/clean_random.seed-17.json --output outputs/tv3-dry-run --allow-synthetic --dry-run

# 3. Đóng gói ZIP để tải lên Kaggle
python scripts/build_tv3_bundle.py
```

Đầu ra ZIP: `dist/vi-typo-calib-tv3.zip`.

## 3. Chạy thật Tuần 1 trên Kaggle GPU (T4 / P100)

1. Tạo Dataset trên Kaggle và upload `dist/vi-typo-calib-tv3.zip` (tùy chọn upload thêm `data/tv2/pilot20.jsonl` nếu muốn thử trên 16 đoạn Wikipedia thật).
2. Import notebook `notebooks/tv3_week1_kaggle.ipynb` vào Kaggle.
3. Trong Settings của Kaggle Notebook: bật **GPU T4 x2 / T4 / P100** và bật **Internet**.
4. Chạy lần lượt các ô trong notebook:
   - Cài thư viện từ `requirements-tv3-kaggle.txt` và lưu `environment_tv3_kaggle.txt` (`pip freeze`).
   - Chạy unit test tự động.
   - Tạo manifest chạy thử 16 chuỗi, chạy AWQ W4A16, lưu checkpoint, nạp lại checkpoint và kiểm tra suy luận.
   - Chạy benchmark 20 prompt và xuất `gpu_estimate.json` dự toán giờ GPU cho 9 lượt Tuần 2 (+25% dự phòng).
   - Nén toàn bộ kết quả thành `/kaggle/working/tv3_week1_outputs.zip`.
5. Tải `tv3_week1_outputs.zip` về và bàn giao cho nhóm (đặc biệt cho **TV4** checkpoint thử + `environment_tv3_kaggle.txt` để TV4 chạy `eval/src/run_eval.py` trên `dev` và `eval/src/bench.py`).

## 4. Chạy Tuần 2 (khi TV1 giao 9 manifest 65.536 token)

Upload thư mục chứa 9 file `<method>.seed-<seed>.json` lên Kaggle Dataset, đặt `MANIFESTS_DIR` và bật `RUN_WEEK2_BATCH = True` trong phần cuối của notebook (hoặc chạy CLI):

```bash
python -m quant batch --manifests-dir /kaggle/input/tv1-manifests --output /kaggle/working/tv3-week2-runs --resume
```

Nếu gần hết 16 GB VRAM khi chạy calibration 512 token, bật `--offload-cpu` (trong `quantize` / `batch`) và đo lại theo bảng dự phòng của kế hoạch.

## 5. Kết quả chạy thử Tuần 1 trên Kaggle Tesla T4 (07/12/2026)

- **Môi trường đã khóa từ lần chạy thật:** `Tesla T4` (`cuda:0`), Python `3.13.16`, `torch==2.11.0+cu130`, `transformers==4.57.1`, `tokenizers==0.22.2`, `safetensors==0.8.0`, `accelerate==1.13.0`, `datasets==4.8.5`, `llmcompressor==0.11.0`, `compressed-tensors==0.16.0`.
- **Cấu hình lượng tử hóa đã tạo:** `quant_method="compressed-tensors"`, `format="pack-quantized"`, `quantization_status="compressed"`, `weights` 4-bit `int` đối xứng `group_size=128`, `input_activations=null`, `output_activations=null`, `ignore=["lm_head"]`.
- **Thời gian & dự toán giờ GPU Tuần 2 (`gpu_estimate.json`):**
  - Chạy thử 16 chuỗi: `72.28 s` (`4.517 s/chuỗi`).
  - Ước tính cũ cho 9 lượt 65.536 token: `2.265` giờ lượng tử hóa + `0.75` giờ đánh giá, có dự phòng 25% là `3.768` giờ. **Chưa đủ để chốt ngân sách** vì thiếu chấm độ nhạy và benchmark; thời gian đánh giá/overhead là giả định. Notebook chung tính lại từ log các giai đoạn. Kiểm tra quota thực tế của tài khoản Kaggle trước tuần 2.
- **Benchmark 4-bit thử trên 20 prompt cố định (`bench_trial_4bit.json`, 3 warm-up, 3 lượt đo, `max_new_tokens=64`):**
  - VRAM sau nạp: `1097.3 MB`; Peak allocated / reserved: `3005.3 MB / 3494.0 MB`.
  - TTFT trung bình / trung vị: `116.46–117.18 ms` / `108.13–110.42 ms`.
  - Tốc độ decode: `16.73–16.79 tok/s` (`1280` token/lượt).

