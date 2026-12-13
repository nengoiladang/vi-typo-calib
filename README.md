# Typo-aware calibration data selection for 4-bit LLM quantization, evaluated on Vietnamese reading comprehension.
Lựa chọn dữ liệu hiệu chuẩn theo độ nhạy với lỗi gõ cho lượng tử hóa LLM tiếng Việt 4-bit.

## Kiểm tra bản merge tuần 1 — 10/12/2026

**Chưa đủ điều kiện nghiệm thu tuần 1.** Đã có dữ liệu và mã các phần; còn thiếu điểm Qwen toàn kho, bằng chứng checkpoint AWQ → đánh giá dev, hai phiếu đọc độc lập và xử lý một nhãn bị đánh dấu sai. Kết quả FP16 cũ còn lệch checksum của Parquet đầu vào. Xem [báo cáo đối chiếu PLAN.md](docs/week1_audit.md).

Chạy phần GPU bằng [notebook nghiệm thu chung trên Kaggle](notebooks/week1_acceptance_kaggle.ipynb), theo [hướng dẫn](docs/week1_kaggle.md). Máy cá nhân chỉ chạy kiểm tra CPU.

## TV1 — tuần 1

- [Ba câu hỏi nghiên cứu, nghiên cứu liên quan và phương pháp](docs/tv1_week1.md)
- [Hợp đồng dữ liệu TV2 → TV1 → TV3](docs/data_contract.md)
- [Notebook Kaggle](notebooks/tv1_week1_kaggle.ipynb) và [hướng dẫn](docs/kaggle.md)
- [Kết quả kiểm tra](docs/verification.md)

Đã có mã tính điểm với cùng continuation, mask loss, bảng điểm theo ID, resume và bộ chọn mẫu cho ba phương pháp × seed 17/42/2026. Chưa chạy Qwen FP16 trên dữ liệu thật. Ví dụ đi kèm dùng văn bản tự soạn, tokenizer ký tự và mô hình nhỏ ngẫu nhiên, được đánh dấu `synthetic_run=true`.

## TV2 — tuần 1

Dùng [20 đoạn Wikipedia](data/tv2/pilot20.jsonl) để chạy thử trước khi chấm [kho 1.000 đoạn](data/tv2/candidates.jsonl).
Bộ Belebele có 180 câu dev và 720 câu test. Xem [cách tạo dữ liệu và rà câu hỏi](docs/tv2_week1.md) trước khi dùng các biến thể.

## TV3 — tuần 1

- [Môi trường, AWQ, checkpoint và runner](docs/tv3_week1.md)
- [Cấu hình lượng tử hóa](quant/config/awq_w4a16.json)
- [Bàn giao và nghiệm thu chung trên Kaggle](docs/week1_kaggle.md)

## TV4 — tuần 1 & tuần 2

- [Bàn giao tuần 1, kết quả FP16 trên dev và benchmark](docs/tv4_week1.md)
- [Bàn giao tuần 2: kiểm tra 30 lượt chạy, cluster bootstrap, biểu đồ thử và cổng ngày 14](docs/tv4_week2.md)
- [Hướng dẫn chạy và cấu trúc bộ chấm](eval/README.md)
- [Checklist nghiệm thu ngày 7](eval/qa/week1_acceptance.md), [bảng kiểm tuần 2](eval/qa/week2_run_quality.md), [cổng ngày 14](eval/qa/day14_protocol_freeze.md) và [nhật ký kiểm tra chéo](eval/qa/cross_check_log.md)

## Chạy trên Kaggle

1. Chạy `python scripts/build_week1_bundle.py` để tạo `dist/vi-typo-calib-week1.zip` gồm mã TV1–TV4 và dữ liệu TV2.
2. Import `notebooks/week1_acceptance_kaggle.ipynb`; thêm ZIP trên dưới dạng Kaggle Dataset.
3. Bật GPU và Internet; chạy các ô theo thứ tự. Notebook dừng khi có bước kiểm tra thất bại.
4. Tải `week1_acceptance_outputs.zip`, gồm điểm, manifest, checkpoint thử, dự đoán dev, môi trường và báo cáo còn thiếu gì.

Notebook riêng của từng thành viên vẫn dùng được; notebook chung mới chạy đủ đường đi TV1 → TV3 → TV4. Chỉ có một checkpoint trial, chưa chạy 9 checkpoint của tuần 2.

## Chạy cục bộ

Python >=3.10 và PyTorch **CPU** cho kiểm tra cục bộ. `requirements-kaggle.txt` cung cấp các phụ thuộc cho toàn bộ bộ kiểm tra; `requirements-tv3-kaggle.txt` thêm backend AWQ để dùng trên Kaggle.

```bash
python -m pip install -e ".[model]"
python -m pip install -r requirements-kaggle.txt
python -m unittest discover -s tests -v
python -m vi_typo_calib validate --input examples/candidates20.jsonl
python -m vi_typo_calib smoke --input examples/candidates20.jsonl --output outputs/smoke20
python -m vi_typo_calib select --scores outputs/smoke20 --output outputs/smoke-selections --token-budget 2048
```

Smoke dùng **2.048 token minh họa**, không phải ngân sách thí nghiệm thật. Hai lệnh sau chỉ chạy **trên Kaggle GPU**, dùng revision đã chốt chung:

```bash
python -m vi_typo_calib score --input data/tv2/candidates.jsonl --exclude-documents data/tv2/exclude_documents.json --revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 --output outputs/qwen-scores --device cuda:0
python -m vi_typo_calib select --scores outputs/qwen-scores --output outputs/calibration-manifests
```

Revision nằm trong cấu hình, không tự lấy nhánh `main` mới nhất. Dùng `data/tv2/pilot20.jsonl` và thư mục riêng cho pilot. Thêm `--resume` để tiếp tục cùng lượt chạy; thay dữ liệu/cấu hình/runtime thì dùng thư mục mới.

## Đầu ra và bất biến

`scores.csv` có ba loss và hai điểm nhạy cho mỗi ID. `scores.jsonl` lưu token IDs/checksum; `run.json` lưu model revision, cấu hình, dữ liệu, runtime và chi phí. Selector chỉ nhận lượt chấm hoàn tất và nguyên vẹn.

Mỗi manifest thật có 65.536 token hữu ích, chuỗi dài tối đa 512; hai hỗn hợp cùng tỷ lệ 50/25/25 và cùng phần chuẩn. Nhóm nhạy lấy top 25% riêng từng lỗi/stratum rồi chọn theo seed. Thiếu dữ liệu gây lỗi, không tự lặp mẫu hoặc đổi tỷ lệ. Chuyển nguyên `token_ids` cho TV3 để tránh lệch token khi tokenize lại.
