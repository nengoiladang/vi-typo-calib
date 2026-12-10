# Chạy phần TV1 trên Kaggle

Để nghiệm thu cả bốn phần sau merge, dùng [notebook chung](week1_kaggle.md). Hướng dẫn này chỉ dành cho TV1; dữ liệu TV2 hiện đã có trong gói mã.

Notebook: `notebooks/tv1_week1_kaggle.ipynb`. Xem thêm [tài liệu notebook chính thức của Kaggle](https://www.kaggle.com/docs/notebooks) cho việc quản lý notebook và dữ liệu của tài khoản.

## Chuẩn bị mã

Chạy từ thư mục gốc dự án:

```bash
python scripts/build_kaggle_bundle.py
```

Đầu ra là `dist/vi-typo-calib-tv1.zip`, gồm mã TV1–TV4, cấu hình, tài liệu, notebook, bộ kiểm tra, dữ liệu TV2 và dữ liệu minh họa. Không đóng gói `.git`, môi trường Python, cache mô hình, thư mục `outputs/` hay dữ liệu riêng.

Import file `.ipynb` vào Kaggle; thêm ZIP mã dưới dạng Dataset. Notebook tìm thư mục đã giải nén chứa `pyproject.toml` và `vi_typo_calib/`, hoặc tự giải nén ZIP đúng tên. Nếu có nhiều gói mã, điền `SOURCE_ROOT` rõ ràng. Mã được sao chép sang `/kaggle/working/vi-typo-calib` để không sửa nguồn input.

## Khi chưa có dữ liệu TV2

Giữ `CANDIDATES=None`, `RUN_FULL_CORPUS=False`. Bật Internet để cài Transformers; smoke không cần GPU. Chạy các ô sẽ kiểm tra mã, chấm 20 ví dụ tổng hợp và tạo 9 manifest với 2.048 token. Thư mục và metadata đều phân biệt smoke với dữ liệu thật.

## Khi có dữ liệu TV2

1. Đưa JSONL đúng `docs/data_contract.md` cùng manifest ID tài liệu đánh giá lên Dataset của bạn. Kiểm tra nhật ký nguồn, loại trùng và ý nghĩa trước khi dùng.
2. Chọn GPU trong cấu hình phiên. Điền `CANDIDATES`, `EXCLUDED_DOCUMENTS` nếu đã có; đặt `RUN_NAME` cho phiên dữ liệu/protocol. `MODEL_REVISION` lấy từ cấu hình đã chốt chung với TV2/TV3/TV4, không tự resolve nhánh main.
3. Chạy pilot 20 đoạn với Qwen2.5-1.5B-Instruct FP16. Xem `pilot20/scores.csv`, `pilot20/mask_audit.json`, thời gian chấm và peak allocation trong `run.json`.
4. TV1/TV2 kiểm tra biến thể không đổi ý; TV3 kiểm tra GPU và môi trường. Nếu dữ liệu/cấu hình thay đổi, tạo `RUN_NAME` mới và chạy lại pilot.
5. Bật `RUN_FULL_CORPUS=True`, chạy lại từ ô cấu hình. `full-corpus/` có bảng điểm toàn kho, `calibration-manifests/` có 9 file đúng 65.536 token/bản. Chấm toàn kho một lần rồi dùng lại điểm cho các seed.
6. Chạy ô cuối để xuất ZIP kết quả trong `/kaggle/working`. Lưu output hoặc tải ZIP. Chuyển manifest token IDs và metadata cho TV3.

Mô hình được cache dưới `/kaggle/working/hf-cache`; ZIP kết quả không chứa trọng số. Notebook lưu `environment.txt` bằng `pip freeze`, nhưng môi trường Kaggle CUDA vẫn cần TV3 xác nhận sau pilot. Không quy đổi số đo smoke CPU thành giờ GPU.

## Tiếp tục lượt bị ngắt

Mỗi ID hoàn tất được flush vào `scores.jsonl`. Sau gián đoạn thông thường, chạy lại cùng ô với `--resume` sẽ bỏ qua các ID đã có. Resume từ **phiên Kaggle mới** cần bản output đã lưu: giải nén ZIP kết quả, thêm vào input, đặt `RESUME_FROM` vào thư mục kết quả đó và dùng output trống.

Phải giữ nguyên dữ liệu, revision, mã chấm, cấu hình và runtime. Chương trình từ chối ghép kết quả khác phiên bản. Nếu `/kaggle/working` đã mất và chưa lưu output, không có checkpoint để phục hồi. Dòng JSON chưa ghi trọn hoặc checksum sai gây lỗi thay vì tự bỏ dữ liệu.

## Các lỗi có chủ đích

| Thông báo | Cách xử lý |
| --- | --- |
| `continuation ... need 64` | TV2 chọn continuation dài hơn theo tokenizer Qwen đã chốt |
| `exceeds max sequence length` | Thu ngắn cửa sổ sạch trước khi tạo lại cả hai loại lỗi |
| `only ... tokens available` | Kiểm tra dung lượng top 25% trong từng stratum; thêm dữ liệu hoặc chốt lại strata trên validation |
| `cannot retain all selected prefixes` | Hạn ngạch stratum quá nhỏ so với chuỗi; điều chỉnh có ghi nhận trước test |
| `Resume refused` | Giữ runtime/cấu hình cũ, hoặc tạo lượt mới; không trộn bảng điểm |
| CUDA không khả dụng | Bật GPU cho phiên Kaggle; chương trình không tự đổi sang smoke |

Chưa có bảng điểm Qwen thật của TV1 trong repo. TV4 đã bàn giao kết quả FP16 lịch sử, xem giới hạn truy vết dữ liệu trong [báo cáo kiểm tra](week1_audit.md). Không có xác nhận thực nghiệm về tốc độ, VRAM, accuracy hoặc tương thích với backend AWQ của TV3.
