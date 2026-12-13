# Bảng kiểm chất lượng lượt chạy Tuần 2 (`DEV`, stage=`full`)

- **Model revision**: `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` | `prompt_hash`: `2b98245bfc0132df6f332873a088ed49d2c5884ee4757d9c2ba97e5d05a1975d`
- **Parquet SHA-256 hiện tại**: `d3984d1a5b2a74e187e43495a6fb9f33ddc83fa1a0556593dd75d72d4d5ac4b5`
- **Tổng hợp lượt chạy**: có mặt `3/30`, **hợp lệ hoàn toàn `0/30`** (`all_runs_valid=False`)
- **Số checkpoint AWQ phân biệt (`quant_run_id`)**: `0`

## 1. Ma trận kiểm tra từng lượt chạy

| Cấu hình | Seed | Điều kiện | Số câu | Accuracy | Parquet SHA | Checksum | ID/Hash/Logp | Handoff TV3 | Trạng thái / Lỗi |
| --- | ---: | --- | ---: | ---: | --- | --- | --- | --- | --- |
| `fp16` | 0 | `clean` | 180/180 | 71.67% | LỆCH | ok | ok | ok | parquet_sha_mismatch |
| `fp16` | 0 | `strip_diacritics` | 180/180 | 68.89% | LỆCH | ok | ok | ok | parquet_sha_mismatch |
| `fp16` | 0 | `swap_adjacent` | 178/178 | 72.47% | LỆCH | ok | ok | ok | parquet_sha_mismatch |
| `clean_random` | 17 | `clean` | 0/180 | - | LỆCH | LỆCH | LỆCH | CHỜ | missing_meta |
| `clean_random` | 17 | `strip_diacritics` | 0/180 | - | LỆCH | LỆCH | LỆCH | CHỜ | missing_meta |
| `clean_random` | 17 | `swap_adjacent` | 0/178 | - | LỆCH | LỆCH | LỆCH | CHỜ | missing_meta |
| `mixed_random` | 17 | `clean` | 0/180 | - | LỆCH | LỆCH | LỆCH | CHỜ | missing_meta |
| `mixed_random` | 17 | `strip_diacritics` | 0/180 | - | LỆCH | LỆCH | LỆCH | CHỜ | missing_meta |
| `mixed_random` | 17 | `swap_adjacent` | 0/178 | - | LỆCH | LỆCH | LỆCH | CHỜ | missing_meta |
| `mixed_sensitive` | 17 | `clean` | 0/180 | - | LỆCH | LỆCH | LỆCH | CHỜ | missing_meta |
| `mixed_sensitive` | 17 | `strip_diacritics` | 0/180 | - | LỆCH | LỆCH | LỆCH | CHỜ | missing_meta |
| `mixed_sensitive` | 17 | `swap_adjacent` | 0/178 | - | LỆCH | LỆCH | LỆCH | CHỜ | missing_meta |
| `clean_random` | 42 | `clean` | 0/180 | - | LỆCH | LỆCH | LỆCH | CHỜ | missing_meta |
| `clean_random` | 42 | `strip_diacritics` | 0/180 | - | LỆCH | LỆCH | LỆCH | CHỜ | missing_meta |
| `clean_random` | 42 | `swap_adjacent` | 0/178 | - | LỆCH | LỆCH | LỆCH | CHỜ | missing_meta |
| `mixed_random` | 42 | `clean` | 0/180 | - | LỆCH | LỆCH | LỆCH | CHỜ | missing_meta |
| `mixed_random` | 42 | `strip_diacritics` | 0/180 | - | LỆCH | LỆCH | LỆCH | CHỜ | missing_meta |
| `mixed_random` | 42 | `swap_adjacent` | 0/178 | - | LỆCH | LỆCH | LỆCH | CHỜ | missing_meta |
| `mixed_sensitive` | 42 | `clean` | 0/180 | - | LỆCH | LỆCH | LỆCH | CHỜ | missing_meta |
| `mixed_sensitive` | 42 | `strip_diacritics` | 0/180 | - | LỆCH | LỆCH | LỆCH | CHỜ | missing_meta |
| `mixed_sensitive` | 42 | `swap_adjacent` | 0/178 | - | LỆCH | LỆCH | LỆCH | CHỜ | missing_meta |
| `clean_random` | 2026 | `clean` | 0/180 | - | LỆCH | LỆCH | LỆCH | CHỜ | missing_meta |
| `clean_random` | 2026 | `strip_diacritics` | 0/180 | - | LỆCH | LỆCH | LỆCH | CHỜ | missing_meta |
| `clean_random` | 2026 | `swap_adjacent` | 0/178 | - | LỆCH | LỆCH | LỆCH | CHỜ | missing_meta |
| `mixed_random` | 2026 | `clean` | 0/180 | - | LỆCH | LỆCH | LỆCH | CHỜ | missing_meta |
| `mixed_random` | 2026 | `strip_diacritics` | 0/180 | - | LỆCH | LỆCH | LỆCH | CHỜ | missing_meta |
| `mixed_random` | 2026 | `swap_adjacent` | 0/178 | - | LỆCH | LỆCH | LỆCH | CHỜ | missing_meta |
| `mixed_sensitive` | 2026 | `clean` | 0/180 | - | LỆCH | LỆCH | LỆCH | CHỜ | missing_meta |
| `mixed_sensitive` | 2026 | `strip_diacritics` | 0/180 | - | LỆCH | LỆCH | LỆCH | CHỜ | missing_meta |
| `mixed_sensitive` | 2026 | `swap_adjacent` | 0/178 | - | LỆCH | LỆCH | LỆCH | CHỜ | missing_meta |

## 2. Kiểm chứng chạy lại một phần trên checkpoint đã tải lại (Reload Reproducibility)

_Chưa có lượt chạy kiểm chứng reload trong `eval/results/reload_check/` (chờ checkpoint 4-bit của TV3)._
