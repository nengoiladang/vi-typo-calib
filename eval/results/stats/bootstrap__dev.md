# Thống kê & Paired Cluster Bootstrap (DEV)

> **Lưu ý giao thức**: Kết quả trên tập `dev` (validation) chỉ phục vụ kiểm tra chất lượng và biểu đồ thử Tuần 2, không dùng làm kết luận kiểm thử cuối cùng.

> **CẢNH BÁO TRUY VẾT**: `data_sha256` trong metadata cũ chưa khớp file Parquet hiện tại — chỉ dùng để tham khảo lịch sử cho đến khi chạy lại đồng bộ. Đã lọc về đúng danh sách ID hiện hành trong `active_manifest.jsonl` (khớp nội dung và hash từng câu giữ lại).

- **Model revision**: `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`; `prompt_hash`: `2b98245bfc0132df6f332873a088ed49d2c5884ee4757d9c2ba97e5d05a1975d`
- **Dữ liệu dùng để phân tích** · `official_tv2_frozen`
- **Dữ liệu khi tạo dự đoán** · `pending_independent_review` (`official_tv2_v1_pending_review`)
- **Số lượt đã nạp**: `3 / 30` (`matrix_complete=False`, seeds mục tiêu `[17, 42, 2026]`)
- **Bootstrap**: `paired_cluster_bootstrap_by_passage_id`, `B=5000`, `seed=2026`, CI 95% (`percentile_2.5_97.5`)
- **Số câu giao cả 3 điều kiện**: `175`

## 1. Bảng chính theo từng điều kiện (`per_condition_all`)

### Accuracy mô tả (Mean ± SD qua các seed hiện có, kèm Cluster Bootstrap CI 95%)

| Điều kiện | Cấu hình | Seeds | Đoạn văn | Số câu | Accuracy (Mean ± SD) | CI 95% |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `clean` | `fp16` | `[0]` | 98 | 177 | 71.75% | [65.12%, 78.09%] |
| `strip_diacritics` | `fp16` | `[0]` | 98 | 177 | 68.93% | [62.50%, 75.28%] |
| `swap_adjacent` | `fp16` | `[0]` | 97 | 175 | 72.57% | [66.10%, 78.82%] |

### Phép so sánh có ghép cặp (Paired Contrasts — đơn vị: điểm phần trăm, pp)

_Chưa có lượt lượng tử hóa 4-bit nào trong thư mục kết quả để tính chênh lệch cặp (chờ checkpoint TV3)._

## 2. Bảng đối chiếu trên tập giao 3 điều kiện (`common_3conditions`)

### Accuracy mô tả (Mean ± SD qua các seed hiện có, kèm Cluster Bootstrap CI 95%)

| Điều kiện | Cấu hình | Seeds | Đoạn văn | Số câu | Accuracy (Mean ± SD) | CI 95% |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `clean` | `fp16` | `[0]` | 97 | 175 | 72.00% | [65.54%, 78.33%] |
| `strip_diacritics` | `fp16` | `[0]` | 97 | 175 | 69.14% | [62.79%, 75.29%] |
| `swap_adjacent` | `fp16` | `[0]` | 97 | 175 | 72.57% | [66.10%, 78.82%] |

### Phép so sánh có ghép cặp (Paired Contrasts — đơn vị: điểm phần trăm, pp)

_Chưa có lượt lượng tử hóa 4-bit nào trong thư mục kết quả để tính chênh lệch cặp (chờ checkpoint TV3)._

## 3. Mức suy giảm do nhiễu trên tập giao 3 điều kiện (`Acc_clean - Acc_noisy`, pp)

| Cấu hình | Điều kiện nhiễu | Seeds | D (pp) | CI 95% (pp) |
| --- | --- | --- | ---: | --- |
| `fp16` | `strip_diacritics` | `[0]` | +2.86 | [-0.58, +6.63] |
| `fp16` | `swap_adjacent` | `[0]` | -0.57 | [-4.62, +3.47] |

_Ghi chú diễn giải (PLAN.md)_: Ba seed (`17, 42, 2026`) chỉ mô tả độ dao động thực nghiệm của chọn mẫu hiệu chuẩn, mức khái quát còn hạn chế. Mọi chênh lệch nhỏ hoặc âm đều giữ nguyên và báo cáo đầy đủ theo bằng chứng.
