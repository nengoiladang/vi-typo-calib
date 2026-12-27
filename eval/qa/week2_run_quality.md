# Bảng kiểm chất lượng lượt chạy Tuần 2 (`DEV`, stage=`full`)

- **Model revision**: `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` | `prompt_hash`: `2b98245bfc0132df6f332873a088ed49d2c5884ee4757d9c2ba97e5d05a1975d`
- **Parquet SHA-256 hiện tại**: `1a4acbe69b3dfe3f38840d056b52666804d5ea49353c664835148424d333d267`
- **Tổng hợp lượt chạy**: có mặt `30/30`, **hợp lệ hoàn toàn `30/30`** (`all_runs_valid=True`)
- **Số checkpoint AWQ phân biệt (`quant_run_id`)**: `9`

## 1. Ma trận kiểm tra từng lượt chạy

| Cấu hình | Seed | Điều kiện | Số câu | Accuracy | Parquet SHA | Checksum | ID/Hash/Logp | Handoff TV3 | Trạng thái / Lỗi |
| --- | ---: | --- | ---: | ---: | --- | --- | --- | --- | --- |
| `fp16` | 0 | `clean` | 177/177 | 71.75% | ok | ok | ok | ok | PASS |
| `fp16` | 0 | `strip_diacritics` | 177/177 | 68.93% | ok | ok | ok | ok | PASS |
| `fp16` | 0 | `swap_adjacent` | 175/175 | 72.57% | ok | ok | ok | ok | PASS |
| `clean_random` | 17 | `clean` | 177/177 | 64.97% | ok | ok | ok | ok | PASS |
| `clean_random` | 17 | `strip_diacritics` | 177/177 | 64.41% | ok | ok | ok | ok | PASS |
| `clean_random` | 17 | `swap_adjacent` | 175/175 | 64.00% | ok | ok | ok | ok | PASS |
| `mixed_random` | 17 | `clean` | 177/177 | 67.23% | ok | ok | ok | ok | PASS |
| `mixed_random` | 17 | `strip_diacritics` | 177/177 | 62.71% | ok | ok | ok | ok | PASS |
| `mixed_random` | 17 | `swap_adjacent` | 175/175 | 65.14% | ok | ok | ok | ok | PASS |
| `mixed_sensitive` | 17 | `clean` | 177/177 | 63.84% | ok | ok | ok | ok | PASS |
| `mixed_sensitive` | 17 | `strip_diacritics` | 177/177 | 61.58% | ok | ok | ok | ok | PASS |
| `mixed_sensitive` | 17 | `swap_adjacent` | 175/175 | 64.00% | ok | ok | ok | ok | PASS |
| `clean_random` | 42 | `clean` | 177/177 | 63.28% | ok | ok | ok | ok | PASS |
| `clean_random` | 42 | `strip_diacritics` | 177/177 | 62.15% | ok | ok | ok | ok | PASS |
| `clean_random` | 42 | `swap_adjacent` | 175/175 | 62.86% | ok | ok | ok | ok | PASS |
| `mixed_random` | 42 | `clean` | 177/177 | 64.97% | ok | ok | ok | ok | PASS |
| `mixed_random` | 42 | `strip_diacritics` | 177/177 | 67.23% | ok | ok | ok | ok | PASS |
| `mixed_random` | 42 | `swap_adjacent` | 175/175 | 66.86% | ok | ok | ok | ok | PASS |
| `mixed_sensitive` | 42 | `clean` | 177/177 | 65.54% | ok | ok | ok | ok | PASS |
| `mixed_sensitive` | 42 | `strip_diacritics` | 177/177 | 65.54% | ok | ok | ok | ok | PASS |
| `mixed_sensitive` | 42 | `swap_adjacent` | 175/175 | 63.43% | ok | ok | ok | ok | PASS |
| `clean_random` | 2026 | `clean` | 177/177 | 64.97% | ok | ok | ok | ok | PASS |
| `clean_random` | 2026 | `strip_diacritics` | 177/177 | 65.54% | ok | ok | ok | ok | PASS |
| `clean_random` | 2026 | `swap_adjacent` | 175/175 | 62.29% | ok | ok | ok | ok | PASS |
| `mixed_random` | 2026 | `clean` | 177/177 | 59.89% | ok | ok | ok | ok | PASS |
| `mixed_random` | 2026 | `strip_diacritics` | 177/177 | 59.89% | ok | ok | ok | ok | PASS |
| `mixed_random` | 2026 | `swap_adjacent` | 175/175 | 61.71% | ok | ok | ok | ok | PASS |
| `mixed_sensitive` | 2026 | `clean` | 177/177 | 65.54% | ok | ok | ok | ok | PASS |
| `mixed_sensitive` | 2026 | `strip_diacritics` | 177/177 | 64.41% | ok | ok | ok | ok | PASS |
| `mixed_sensitive` | 2026 | `swap_adjacent` | 175/175 | 65.71% | ok | ok | ok | ok | PASS |

## 2. Kiểm chứng chạy lại một phần trên checkpoint đã tải lại (Reload Reproducibility)

| Lượt đối chiếu | Số câu chạy lại | `max \|Δ logp\|` | Số câu đổi nhãn | `quant_run_id` | Kết quả |
| --- | ---: | ---: | ---: | --- | --- |
| `mixed_sensitive__seed-17__clean__dev` | 56 | `0.000e+00` | 0 | `29da85f6cd10` | PASS |
