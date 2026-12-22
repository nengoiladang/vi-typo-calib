# Nghiệm thu tuần 1 trên Kaggle

Không chạy mô hình thật hoặc GPU ở local. Máy cá nhân chỉ kiểm tra CPU và tạo ZIP.

## Chạy

1. Tạo gói: `python scripts/build_week1_bundle.py`. File `dist/vi-typo-calib-week1.zip` chứa mã TV1–TV4, dữ liệu TV2, tests và notebook; không chứa cache, môi trường local, trọng số hoặc output GPU cũ.
2. Tạo Kaggle Dataset chứa ZIP này. Import `notebooks/week1_acceptance_kaggle.ipynb`, thêm Dataset, bật Internet và GPU (T4 là cấu hình có báo cáo thử của nhóm).
3. Chạy các ô theo thứ tự. Revision đã chốt chung; không cần sửa đường dẫn nếu chỉ có một ZIP đúng tên. Notebook kiểm tra CPU và nguồn dữ liệu trước GPU, không mở khóa test.
4. Tải `week1_acceptance_outputs.zip` trong `/kaggle/working`. Không chỉ tải CSV: giữ cả Parquet, checkpoint, hash và môi trường để TV4 kiểm chứng được.

`requirements-tv3-kaggle.txt` khóa backend AWQ và các thư viện trực tiếp. Phiên đã được nhóm báo cáo dùng PyTorch `2.11.0+cu130`; llmcompressor 0.11.0 yêu cầu torch 2.10–2.11. Cell cài đặt giữ bản CUDA PyTorch của Kaggle qua constraints. Nếu pip báo không tương thích, chọn môi trường Kaggle phù hợp trước khi tiếp tục; không dùng `--no-deps` để bỏ kiểm tra. Môi trường mới phải lưu `environment_kaggle.txt` và kiểm tra lại pilot.

## Đầu ra

| Đường dẫn trong ZIP kết quả | Nội dung |
| --- | --- |
| `scoring/pilot20/` | Điểm Qwen FP16 trên 20 đoạn, mask audit 60 trường hợp, metadata/thời gian |
| `scoring/full/` | Điểm thật của 1.000 đoạn, cùng continuation cho ba đầu vào |
| `selections/` | 9 manifest, mỗi bản đúng 65.536 token; chưa phải 9 checkpoint |
| `trial_manifest.json` | 16 chuỗi từ mixed_sensitive seed 17, token ID giữ nguyên từ selector; ngân sách trial ghi riêng |
| `quant_trial/` | Checkpoint AWQ, `run_meta.json`, bằng chứng packed W4A16, hash và reload |
| `eval/data/`, `eval/per_item/` | Parquet thực sự dùng và sáu bảng dev: FP16 + trial × ba điều kiện |
| `eval/diagnostics/`, `eval/bench/` | QA, kiểm tra batch, VRAM/latency với cùng 20 prompt |
| `gpu_estimate.json`, `stage_timings.jsonl` | Dự toán cho 9 lượt tuần 2, chi phí scoring/eval/benchmark và 25% dự phòng; log từng bước |
| `acceptance.json`, `environment_kaggle.txt` | Phân biệt pipeline đủ bằng chứng với tuần 1 hoàn tất; toàn bộ phiên bản đã cài |

Phần scale AWQ dùng BF16 như cấu hình TV3; FP16 reference và điểm nhạy dùng FP16. Cả hai dùng SDPA. Benchmark vẫn phải ghi khác biệt dtype của mô hình lượng tử hóa để diễn giải số đo đúng.

## Chạy tiếp khi mất phiên

Giữ nguyên ZIP mã, dữ liệu, cấu hình và môi trường. Trong phiên mới, giải nén ZIP kết quả về `/kaggle/working/week1_acceptance` trước khi chạy notebook. Scoring/evaluation dùng `--resume`; checkpoint hoàn tất được xác minh trước khi bỏ qua. Không ghép kết quả với revision hoặc dữ liệu đã sửa.

Nếu AWQ bị ngắt giữa chừng, checkpoint chưa được coi là hợp lệ: giữ thư mục lỗi để kiểm tra log và dùng `OUT` mới cho notebook. Runner tuần 2 có `--resume` và tự lưu attempt mới cho lượt chưa hoàn tất. Không lượng tử hóa tiếp trên checkpoint dở.

`acceptance.json` giữ `week1_complete=false` khi thiếu lượt duyệt độc lập, còn nhãn chưa xử lý hoặc chưa khóa chính thức. Xem [bản khóa tạm và cách tính lại trên CPU](week1_review.md). Chỉ loại ID và giữ nguyên đầu vào của các câu còn lại thì có thể dùng lại dự đoán đã xác minh.
