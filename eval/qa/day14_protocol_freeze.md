# Biên bản kỹ thuật ngày 14

**Đạt 6/6 kiểm tra kỹ thuật.** Có thể chuẩn bị tuần 3. Việc chấm test cần [quyết định của nhóm](day14_team_decision.md).

## 1. Kiểm tra trước test

| Hạng mục | Kết quả | Bằng chứng |
|---|---|---|
| Dữ liệu TV2 đã khóa, hết cặp chờ phân xử | Đạt | tv2_status=frozen, unresolved_pairs=0 |
| Đã rà 20 nhãn và xử lý câu mơ hồ | Đạt | reviewed=20/20, excluded=['bele-e4963e8206d39259-2'], unresolved=[], checksum_ok=True, doc=True |
| Đủ 30 lượt dev hợp lệ | Đạt | valid=30/30 (synthetic=False) |
| Chín checkpoint khớp manifest | Đạt | distinct_quant_run_ids=9/9, manifests=9/9 |
| Đã đối chiếu lượt nạp lại độc lập | Đạt | quant_reload_verified=1 |
| Tập test vẫn khóa, chưa thấy dự đoán test | Đạt | active_split=dev, TV2=locked, allow_test_eval=False, test_outputs_present=False |

Lượt `mixed_sensitive__seed-17__clean__dev` gồm 56 câu từ 32 đoạn. Có 0 đáp án thay đổi. Sai lệch tuyệt đối lớn nhất của 224 điểm log-xác suất bằng 0 với ngưỡng 0.01.

Bảng SHA-256 từ Kaggle khớp 81 tệp thuộc 9 checkpoint. Kiểm tra toàn vẹn bằng chứng đạt.

## 2. Cấu hình và mẫu số

- Mô hình `Qwen/Qwen2.5-1.5B-Instruct@989aa7980e4cf806f80c7fef2b1adb7bc71aa306`
- Prompt `belebele-vi-mc-v1` · SHA-256 `2b98245bfc0132df6f332873a088ed49d2c5884ee4757d9c2ba97e5d05a1975d`
- Parquet · SHA-256 `1a4acbe69b3dfe3f38840d056b52666804d5ea49353c664835148424d333d267`
- ID và quy tắc loại · SHA-256 `9d9654e4467b73c0a858a2a636ec174e1dcb7306c564fa4e9001e71aab620bde`
- F dùng chung seed 0. C, R và S dùng các seed `[17, 42, 2026]`.
- Bootstrap ghép cặp theo đoạn văn với B = 5000, seed 2026, CI 95% theo phân vị.

| Tập | Chuẩn | Mất dấu | Đảo ký tự | Dự đoán trên 10 mô hình |
|---|---:|---:|---:|---:|
| dev | 177 | 177 | 175 | 5290 |
| test | 711 | 709 | 703 | 21230 |

Số dự đoán test là dự toán. [Bản cấu hình chi tiết](../results/diagnostics/day14_gate.json) lưu thêm mã kiểm tra tệp test, manifest và thông số benchmark.

## 3. Quy tắc chấm và tổng hợp

Chấm từng nhãn A–D ngay sau prompt bằng log-xác suất FP32. Khi hòa, chọn nhãn đầu tiên theo thứ tự A–D. Loại lượt có điểm không hữu hạn hoặc có prompt bị cắt.

Ghép câu chuẩn với từng lỗi trên ID còn hiệu lực của lỗi đó. Dùng giao ba điều kiện khi so chéo lỗi. G là trung bình đều của S trừ R trên hai lỗi và ba seed. Mỗi lần bootstrap rút lại đoạn văn, giữ nguyên các câu cùng đoạn, các cấu hình và seed, rồi tính lại mẫu số cho từng lỗi. Tách bộ INV/DIR khỏi G.

Ba biểu đồ trình bày [độ chính xác theo điều kiện, chênh lệch kèm CI và chi phí GPU](../../docs/tv4_week2.md). Kiểm tra tự động xác nhận dữ liệu đã phân xử. Hai phiếu dùng chung nguồn đánh giá. [Quyết định ngày 14](day14_team_decision.md) ghi phạm vi sử dụng kết quả.
