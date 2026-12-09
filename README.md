# Typo-aware calibration data selection for 4-bit LLM quantization, evaluated on Vietnamese reading comprehension.
Lựa chọn dữ liệu hiệu chuẩn theo độ nhạy với lỗi gõ cho lượng tử hóa LLM tiếng Việt 4-bit.

## TV1 — tuần 1

- [Ba câu hỏi nghiên cứu, nghiên cứu liên quan và phương pháp](docs/tv1_week1.md)
- [Hợp đồng dữ liệu TV2 → TV1 → TV3](docs/data_contract.md)
- [Notebook Kaggle](notebooks/tv1_week1_kaggle.ipynb) và [hướng dẫn](docs/kaggle.md)
- [Kết quả kiểm tra](docs/verification.md)

Đã có mã tính điểm với cùng continuation, mask loss, bảng điểm theo ID, resume và bộ chọn mẫu cho ba phương pháp × seed 17/42/2026. Chưa chạy Qwen FP16 trên dữ liệu thật. Ví dụ đi kèm dùng văn bản tự soạn, tokenizer ký tự và mô hình nhỏ ngẫu nhiên, được đánh dấu `synthetic_run=true`.

## TV2 — tuần 1

Dùng [20 đoạn Wikipedia](data/tv2/pilot20.jsonl) để chạy thử trước khi chấm [kho 1.000 đoạn](data/tv2/candidates.jsonl).
Bộ Belebele có 180 câu dev và 720 câu test. Xem [cách tạo dữ liệu và rà câu hỏi](docs/tv2_week1.md) trước khi dùng các biến thể.

## TV4 — tuần 1

- [Bàn giao tuần 1, kết quả FP16 trên dev và benchmark](docs/tv4_week1.md)
- [Hướng dẫn chạy và cấu trúc bộ chấm](eval/README.md)
- [Checklist nghiệm thu ngày 7](eval/qa/week1_acceptance.md) và [nhật ký kiểm tra chéo](eval/qa/cross_check_log.md)

## Chạy trên Kaggle

1. Tạo gói mã bằng `python scripts/build_kaggle_bundle.py`, hoặc dùng ZIP đã tạo trong `dist/`.
2. Import `notebooks/tv1_week1_kaggle.ipynb`; thêm `dist/vi-typo-calib-tv1.zip` dưới dạng Kaggle Dataset.
3. Chạy smoke test. Thêm dữ liệu TV2 dưới dạng Kaggle Dataset và đặt `CANDIDATES` trong notebook.
4. Bật GPU, chạy pilot 20 đoạn, xem audit rồi bật `RUN_FULL_CORPUS=True` để chấm toàn kho và xuất 9 manifest.

Lưu output notebook/ZIP để tiếp tục ở phiên sau. Notebook không thực hiện AWQ hay chấm Belebele; đó là phần việc TV3/TV4.

## Chạy cục bộ

Python >=3.10. Chọn PyTorch phù hợp thiết bị trước; extra `model` thêm Transformers và các thư viện cần thiết. Các ràng buộc trong `pyproject.toml` chưa phải khóa môi trường GPU của TV3.

```bash
python -m pip install -e ".[model]"
python -m unittest discover -s tests -v
python -m vi_typo_calib validate --input examples/candidates20.jsonl
python -m vi_typo_calib smoke --input examples/candidates20.jsonl --output outputs/smoke20
python -m vi_typo_calib select --scores outputs/smoke20 --output outputs/smoke-selections --token-budget 2048
```

Smoke dùng **2.048 token minh họa**, không phải ngân sách thí nghiệm thật. Lệnh `score` chạy mô hình pretrained FP16, yêu cầu commit SHA cố định:

```bash
python -m vi_typo_calib score --input data/private/candidates.jsonl --revision COMMIT_SHA_40_KY_TU --output outputs/qwen-scores --device cuda:0
python -m vi_typo_calib select --scores outputs/qwen-scores --output outputs/calibration-manifests
```

Notebook tự resolve SHA một lần và lưu lại; không truyền chuỗi placeholder trên vào CLI. Thêm `--limit 20` và dùng thư mục riêng cho pilot. Thêm `--resume` để tiếp tục cùng lượt chạy; thay dữ liệu/cấu hình/runtime thì dùng thư mục mới. Có thể truyền `--exclude-documents` để kiểm tra giao ID tài liệu với dev/test.

## Đầu ra và bất biến

`scores.csv` có ba loss và hai điểm nhạy cho mỗi ID. `scores.jsonl` lưu token IDs/checksum; `run.json` lưu model revision, cấu hình, dữ liệu, runtime và chi phí. Selector chỉ nhận lượt chấm hoàn tất và nguyên vẹn.

Mỗi manifest thật có 65.536 token hữu ích, chuỗi dài tối đa 512; hai hỗn hợp cùng tỷ lệ 50/25/25 và cùng phần chuẩn. Nhóm nhạy lấy top 25% riêng từng lỗi/stratum rồi chọn theo seed. Thiếu dữ liệu gây lỗi, không tự lặp mẫu hoặc đổi tỷ lệ. Chuyển nguyên `token_ids` cho TV3 để tránh lệch token khi tokenize lại.
