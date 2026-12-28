# Nhật ký kiểm tra chéo TV4

## Tuần 2 sau Kaggle

- Dùng tên C/R/S của TV1 và revision Qwen đã ghim. TV2 đã khóa phiên bản, có 177/177/175 câu dev. [Thông tin kiểm duyệt](../../docs/tv2_week2.md) nêu rõ giới hạn về tính độc lập của hai phiếu.
- [TV3](../../docs/tv3_week2.md) đã hoàn tất chín checkpoint và CT08. Đã đối chiếu R42 với lần chạy thứ hai và kiểm tra lại metadata AWQ qua 27 mã thực thi. Các bản chép dự đoán trong thư mục mốc tiến độ chỉ dùng kiểm tính nhất quán.
- [TV4](../../docs/tv4_week2.md) đã kiểm tra toàn bộ dự đoán và đối chiếu G với TV1. Ngày 28/12/2026, lượt nạp lại S17 trên T4 khớp 56 đáp án và 224 điểm. [Bản ghi nhập](../results/reload_check/import.json) lưu mã ZIP, bốn tệp nguồn và các mã thực thi. Kết quả chạy lại chỉ dùng kiểm chứng, không cộng thêm vào 5.290 dự đoán dev.
- Chạy lại kiểm tra của TV2 với metadata AWQ chính. Đủ 9 mã lượt, khớp 352 cặp TIR và 80 đầu vào phụ. Bảng R/S của TV1 và bốn tệp thống kê dev tính lại khớp bản đã lưu. [Biên bản kỹ thuật](day14_protocol_freeze.md) đạt 6/6. [Giao thức ngày 14](day14_team_decision.md) đã chốt, gồm 320 dự đoán INV/DIR riêng. Nhóm chấp nhận kết quả phân xử ngày 27/12 và hủy lượt đọc độc lập bổ sung. Test vẫn khóa.

## Tuần 1 tại thời điểm bàn giao

Ghi nhận các điểm lệch/phụ thuộc giữa các thành viên (TV4 không tự ý đổi quy tắc của TV1/TV2/TV3).

| Hạng mục | Chi tiết phát hiện | Cần ai xử lý | Trạng thái |
| --- | --- | --- | --- |
| **Tên ID cấu hình** | Mã TV1 (`vi_typo_calib/selection.py`) dùng `clean_random`, `mixed_random`, `mixed_sensitive`, trong khi plan TV4 tạm ghi `std_random`, `mix_random`, `mix_sensitivity`. TV4 đang dùng đúng ID của TV1 (`eval/config/eval.yaml`) và ghi bảng alias. | **TV1**, **TV3** | Chờ xác nhận thống nhất 1 bộ tên duy nhất |
| **Trạng thái dữ liệu TV2** | `data/tv2/version.json` đang ở `status = "pending_independent_review"` vì TV1 và TV2 chưa hoàn tất đọc độc lập `review_tv1.csv` / `review_tv2.csv` (100 cặp). Kết quả Tuần 1 của TV4 gắn nhãn chạy trên bản v1 chưa khóa; cần chạy lại khi TV2 đóng băng. | **TV1**, **TV2** | TODO: chờ TV1+TV2 hoàn tất rà nghĩa |
| **10 câu thiếu `swap_adjacent`** | `data/tv2/missing_pairs.json` có 10 câu `no_eligible_word` (2 ở `dev`: `bele-4b9bccaf6180f4f1-1`, `bele-b21489501e94be94-1`; 8 ở `test`). TV4 giữ nguyên (dev `swap_adjacent` = 178 câu) và `qa_checks.py` báo giao ID 3 điều kiện = 178. | **TV2** (xác nhận giữ nguyên khi đóng băng) | Đã xử lý tường minh trong mã TV4 |
| **Commit SHA mô hình gốc** | TV2 đã khóa tokenizer tại `Qwen/Qwen2.5-1.5B-Instruct@989aa7980e4cf806f80c7fef2b1adb7bc71aa306`. TV4 đang ghim đúng SHA này trong `eval/config/eval.yaml` và kiểm tra `model.config._commit_hash`. | **TV1**, **TV3** | Chờ xác nhận dùng chung SHA này cho toàn nhóm |
| **Checkpoint 4-bit thử & backend AWQ** | Chưa có đường dẫn checkpoint AWQ W4A16 thử và danh sách gói lượng tử hóa (`llmcompressor` / `compressed-tensors` hay `autoawq`) từ TV3 để nạp lại trên Kaggle. | **TV3** | TODO: chờ TV3 bàn giao checkpoint & lockfile |
| **Lượt chạy GPU (~16 GB VRAM)** | Máy cục bộ của TV4 chỉ có RTX 3050 4 GB + PyTorch CPU, không chạy được FP16 Qwen2.5-1.5B. Cần lượt GPU Kaggle T4/P100 để chạy `eval/notebooks/tv4_week1_kaggle.ipynb`. | **TV3** (điều phối lịch GPU) & **TV4** | Đã chạy kiểm chứng trên Kaggle T4 |
| **Lỗi tràn `NaN` với `fp16 + eager` trên Tesla T4** | Thực nghiệm trên Kaggle Tesla T4 (`torch 2.11.0+cu130`, `transformers 4.57.1`): `Qwen2.5-1.5B-Instruct` với `float16 + attn_implementation="eager"` sinh toàn bộ `NaN` logits (cả khi bật và tắt deterministic); đổi sang `attn_implementation="sdpa"` cho kết quả hữu hạn và khớp `fp32`. TV1 (`vi_typo_calib/models.py`) hiện đang đặt `eager` nên cần kiểm tra/cập nhật khi chạy thật trên T4. | **TV1**, **TV3** | Đã sửa sang `sdpa` ở TV4; báo TV1/TV3 |
