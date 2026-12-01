# Kết quả kiểm tra TV1 tuần 1

Thực hiện ngày **01/12/2026**, trên máy cục bộ Windows, Python **3.13.7**, PyTorch **2.14.0+cpu**. Kiểm tra tích hợp dùng Transformers **4.57.1** trong `.venv` của dự án. Máy cục bộ không có CUDA khả dụng.

## Bộ kiểm tra mã: 18/18 đạt

Lệnh: `.venv/Scripts/python -m unittest discover -s tests -v` (trên Kaggle dùng `python -m unittest discover -s tests -v`).

- Đối chiếu NLL với giá trị giải tích, kiểm tra đúng logit dự đoán token đầu continuation.
- Prefix/padding không góp trực tiếp vào loss; đếm nhãn đúng, lấy trung bình từng chuỗi, tích lũy FP32 từ logit FP16.
- Cùng một dãy target IDs, tokenize continuation một lần; prefix khác độ dài vẫn chấm đúng; batch và từng chuỗi cho kết quả khớp trong sai số kiểm tra.
- Với prefix giống hệt nhau, điểm nhạy bằng 0. Từ chối loss không hữu hạn, continuation ngắn, chuỗi quá dài, ID trùng, split đánh giá, giao document ID và biến thể không thay đổi.
- So sánh trực tiếp với masked loss của **Qwen2 một layer, trọng số khởi tạo ngẫu nhiên**, FP16; kiểm tra cả batch có padding và từng chuỗi riêng. Không tải checkpoint Qwen pretrained trong kiểm tra này.
- Giả lập gián đoạn sau một ID, tiếp tục mà không lặp ID; kiểm tra resume khi đã hoàn tất, từ chối cấu hình khác và phát hiện checksum sai.
- Tạo 9 manifest từ fixture token: đúng **65.536 token/bản**, phần chuẩn chung giữa hai hỗn hợp, top 25% riêng từng lỗi/stratum, giữ điểm âm, không lặp `(ID, loại)`, seed tái lập và không phụ thuộc thứ tự đầu vào.
- Kiểm tra làm tròn hạn ngạch, chỉ cắt continuation, giữ prefix và báo lỗi khi thiếu dung lượng/không thể khớp ngân sách.

## Chạy thử 20 đoạn minh họa: đạt

Đầu vào: `examples/candidates20.jsonl`, 20 đoạn tự soạn. Backend: `SYNTHETIC-untrained-causal-smoke`, tokenizer ký tự, trọng số FP16 ngẫu nhiên; 64 ký tự-token continuation mỗi đoạn. **Không phải 64 token Qwen.**

| Sản phẩm | Kết quả |
| --- | --- |
| `examples/smoke_results/scoring/scores.csv` | 20 dòng theo ID, mỗi dòng ba loss và hai điểm nhạy |
| `examples/smoke_results/scoring/scores.jsonl` | 20 dòng đầy đủ token IDs/checksum, cùng target cho ba điều kiện |
| `examples/smoke_results/scoring/run.json` | `status=complete`, `synthetic_run=true`; có phiên bản và thời gian CPU |
| `examples/smoke_results/selections/` | 9 manifest cho 17/42/2026, **2.048 token minh họa/bản** |

Run ID của bảng minh họa: `a5ac5227beea25a41cbedd7ba6dd3f3ac6b12060f7f24828901f3dfd2037ae99`.
SHA-256 của `scores.jsonl`: `069ce1cff4ff302d41a217741bd894b0f7a1e046e8420941271a489637088d89`.

Thời gian trong `run.json` chỉ đo chấm mô hình nhỏ trên CPU, không gồm khởi động Python/tải thư viện; không dùng số này để dự toán Qwen hay giờ GPU.

## Notebook và gói Kaggle

Notebook có 15 ô, gồm 8 ô code; tất cả code đã kiểm tra cú pháp. Đã thực thi đường chạy **smoke** từ gói ZIP: giải nén, sao chép mã, chạy 18 kiểm tra, validate/chấm 20 đoạn, tạo 9 manifest, đóng ZIP kết quả, resume lượt đã hoàn tất và đối chiếu lại manifest có sẵn.

Kiểm tra notebook dùng thư mục cục bộ thay `/kaggle/input` và `/kaggle/working`, thư viện đã cài đúng phiên bản thay cho việc gọi pip lần nữa, bỏ phần hiển thị `FileLink`. Các nhánh pilot/full Qwen được bỏ qua đúng thiết kế khi `CANDIDATES=None`. Nhật ký kiểm tra lưu tại `examples/smoke_results/notebook_validation.json`. Đây **không phải** một phiên GPU Kaggle đã chạy.

`scripts/build_kaggle_bundle.py` kiểm tra CRC của ZIP và chỉ đóng gói các thư mục được liệt kê. Không kèm môi trường Python, cache mô hình hoặc dữ liệu riêng.

## Chưa thực hiện vì thiếu phụ thuộc

- Chấm pilot 20 đoạn và toàn bộ kho ứng viên bằng Qwen2.5-1.5B-Instruct pretrained FP16 trên Kaggle.
- Đọc độc lập các biến thể thật cùng TV2, kiểm chứng loại trùng/gần trùng và rò rỉ benchmark.
- Xác nhận VRAM/thời gian GPU và adapter nhận token IDs của backend AWQ do TV3 chọn.
- Tạo checkpoint AWQ và accuracy Belebele; các phần này thuộc TV3/TV4.

Không có số liệu khoa học giả định được dùng thay cho các bước còn thiếu trên.
