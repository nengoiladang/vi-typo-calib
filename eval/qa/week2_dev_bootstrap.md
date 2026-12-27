# Thống kê & Paired Cluster Bootstrap (DEV)

> **Lưu ý giao thức**: Kết quả trên tập `dev` (validation) chỉ phục vụ kiểm tra chất lượng và biểu đồ thử Tuần 2, không dùng làm kết luận kiểm thử cuối cùng.

- **Model revision**: `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`; `prompt_hash`: `2b98245bfc0132df6f332873a088ed49d2c5884ee4757d9c2ba97e5d05a1975d`
- **Dữ liệu dùng để phân tích** · `official_tv2_frozen`
- **Dữ liệu khi tạo dự đoán** · `frozen` (`official_tv2_frozen`)
- **Số lượt đã nạp**: `30 / 30` (`matrix_complete=True`, seeds mục tiêu `[17, 42, 2026]`)
- **Bootstrap**: `paired_cluster_bootstrap_by_passage_id`, `B=5000`, `seed=2026`, CI 95% (`percentile_2.5_97.5`)
- **Số câu giao cả 3 điều kiện**: `175`

## Chỉ số chính và phân tích ghép cặp theo PLAN

**G = +0.19 điểm phần trăm** với CI 95% [-1.94, +2.32]. Mỗi lỗi và mỗi seed có trọng số như nhau. Độ lệch chuẩn mẫu giữa ba seed bằng 3.60 điểm phần trăm.

| Seed | S − R bỏ dấu | S − R đảo ký tự | G theo seed |
| --- | ---: | ---: | ---: |
| 17 | -1.13 | -1.14 | -1.14 |
| 42 | -1.69 | -3.43 | -2.56 |
| 2026 | +4.52 | +4.00 | +4.26 |

Cùng một lần rút từ toàn bộ đoạn văn cho hai lỗi, tính lại mẫu số riêng từng lỗi. Các bảng mô tả bên dưới có thể khác nhẹ về CI vì lấy mẫu riêng từng điều kiện.

| Lỗi | Cặp | Phép đo | Ước lượng | CI 95% |
| --- | ---: | --- | ---: | --- |
| strip_diacritics | 177 | Giảm biên nhãn đúng F | +0.410 | [+0.199, +0.654] |
| strip_diacritics | 177 | Spearman TIR và giảm biên F | +0.004 | [-0.141, +0.146] |
| strip_diacritics | 177 | D_C − D_F (pp) | -2.448 | [-6.852, +1.524] |
| strip_diacritics | 177 | D_C − D_R (pp) | -0.377 | [-2.564, +1.705] |
| strip_diacritics | 177 | S − R (pp) | +0.565 | [-2.312, +3.279] |
| strip_diacritics | 177 | D_R − D_S (pp) | -0.377 | [-3.131, +2.248] |
| swap_adjacent | 175 | Giảm biên nhãn đúng F | +0.289 | [+0.015, +0.590] |
| swap_adjacent | 175 | Spearman TIR và giảm biên F | +0.023 | [-0.116, +0.161] |
| swap_adjacent | 175 | D_C − D_F (pp) | +2.095 | [-2.306, +6.410] |
| swap_adjacent | 175 | D_C − D_R (pp) | +1.905 | [-0.592, +4.505] |
| swap_adjacent | 175 | S − R (pp) | -0.190 | [-2.959, +2.607] |
| swap_adjacent | 175 | D_R − D_S (pp) | -1.143 | [-4.094, +1.734] |

### Thay đổi quyết định từ câu chuẩn sang câu nhiễu

| Lỗi | Mô hình.seed | Cặp | Đúng → sai | Sai → đúng | Sai → sai khác | Giữ đáp án | Giữ đáp án và giảm biên | Hòa trên câu nhiễu |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| strip_diacritics | clean_random.17 | 177 | 5 | 4 | 4 | 92.66% | 90 | 1 |
| strip_diacritics | clean_random.42 | 177 | 7 | 5 | 4 | 90.96% | 96 | 1 |
| strip_diacritics | clean_random.2026 | 177 | 4 | 5 | 6 | 91.53% | 101 | 1 |
| strip_diacritics | fp16.0 | 177 | 8 | 3 | 1 | 93.22% | 103 | 1 |
| strip_diacritics | mixed_random.17 | 177 | 11 | 3 | 3 | 90.40% | 84 | 2 |
| strip_diacritics | mixed_random.42 | 177 | 3 | 7 | 2 | 93.22% | 93 | 2 |
| strip_diacritics | mixed_random.2026 | 177 | 5 | 5 | 5 | 91.53% | 90 | 0 |
| strip_diacritics | mixed_sensitive.17 | 177 | 6 | 2 | 1 | 94.92% | 93 | 0 |
| strip_diacritics | mixed_sensitive.42 | 177 | 3 | 3 | 3 | 94.92% | 91 | 1 |
| strip_diacritics | mixed_sensitive.2026 | 177 | 5 | 3 | 1 | 94.92% | 87 | 1 |
| swap_adjacent | clean_random.17 | 175 | 7 | 5 | 4 | 90.86% | 87 | 1 |
| swap_adjacent | clean_random.42 | 175 | 5 | 4 | 4 | 92.57% | 89 | 0 |
| swap_adjacent | clean_random.2026 | 175 | 11 | 6 | 1 | 89.71% | 74 | 2 |
| swap_adjacent | fp16.0 | 175 | 6 | 7 | 0 | 92.57% | 99 | 0 |
| swap_adjacent | mixed_random.17 | 175 | 9 | 5 | 4 | 89.71% | 78 | 1 |
| swap_adjacent | mixed_random.42 | 175 | 6 | 9 | 2 | 90.29% | 92 | 2 |
| swap_adjacent | mixed_random.2026 | 175 | 6 | 9 | 2 | 90.29% | 84 | 1 |
| swap_adjacent | mixed_sensitive.17 | 175 | 7 | 7 | 3 | 90.29% | 91 | 2 |
| swap_adjacent | mixed_sensitive.42 | 175 | 8 | 4 | 4 | 90.86% | 83 | 1 |
| swap_adjacent | mixed_sensitive.2026 | 175 | 4 | 4 | 7 | 91.43% | 86 | 2 |

## 1. Bảng chính theo từng điều kiện (`per_condition_all`)

### Accuracy mô tả (Mean ± SD qua các seed hiện có, kèm Cluster Bootstrap CI 95%)

| Điều kiện | Cấu hình | Seeds | Đoạn văn | Số câu | Accuracy (Mean ± SD) | CI 95% |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `clean` | `fp16` | `[0]` | 98 | 177 | 71.75% | [65.12%, 78.09%] |
| `clean` | `clean_random` | `[17, 42, 2026]` | 98 | 177 | 64.41% ± 0.98% | [57.94%, 70.72%] |
| `clean` | `mixed_random` | `[17, 42, 2026]` | 98 | 177 | 64.03% ± 3.76% | [57.86%, 70.06%] |
| `clean` | `mixed_sensitive` | `[17, 42, 2026]` | 98 | 177 | 64.97% ± 0.98% | [58.62%, 71.14%] |
| `strip_diacritics` | `fp16` | `[0]` | 98 | 177 | 68.93% | [62.50%, 75.28%] |
| `strip_diacritics` | `clean_random` | `[17, 42, 2026]` | 98 | 177 | 64.03% ± 1.73% | [57.47%, 70.43%] |
| `strip_diacritics` | `mixed_random` | `[17, 42, 2026]` | 98 | 177 | 63.28% ± 3.70% | [56.85%, 69.63%] |
| `strip_diacritics` | `mixed_sensitive` | `[17, 42, 2026]` | 98 | 177 | 63.84% ± 2.04% | [57.36%, 70.24%] |
| `swap_adjacent` | `fp16` | `[0]` | 97 | 175 | 72.57% | [66.10%, 78.82%] |
| `swap_adjacent` | `clean_random` | `[17, 42, 2026]` | 97 | 175 | 63.05% ± 0.87% | [56.55%, 69.30%] |
| `swap_adjacent` | `mixed_random` | `[17, 42, 2026]` | 97 | 175 | 64.57% ± 2.62% | [57.95%, 70.95%] |
| `swap_adjacent` | `mixed_sensitive` | `[17, 42, 2026]` | 97 | 175 | 64.38% ± 1.19% | [57.63%, 70.70%] |

### Phép so sánh có ghép cặp (Paired Contrasts — đơn vị: điểm phần trăm, pp)

| Điều kiện | Phép so sánh | LHS − RHS | Seeds | Δ (pp) | Boot SE (pp) | CI 95% (pp) |
| --- | --- | --- | --- | ---: | ---: | --- |
| `clean` | `S_minus_R` | `mixed_sensitive - mixed_random` | `[17, 42, 2026]` | +0.94 | 1.21 | [-1.48, +3.30] |
| `clean` | `R_minus_C` | `mixed_random - clean_random` | `[17, 42, 2026]` | -0.38 | 1.47 | [-3.18, +2.55] |
| `clean` | `sensitive_vs_clean_calib` | `mixed_sensitive - clean_random` | `[17, 42, 2026]` | +0.56 | 1.22 | [-1.74, +3.07] |
| `clean` | `quant_minus_fp16` | `clean_random - fp16` | `[17, 42, 2026]` | -7.34 | 2.86 | [-13.03, -1.87] |
| `clean` | `quant_minus_fp16` | `mixed_random - fp16` | `[17, 42, 2026]` | -7.72 | 2.77 | [-13.26, -2.42] |
| `clean` | `quant_minus_fp16` | `mixed_sensitive - fp16` | `[17, 42, 2026]` | -6.78 | 2.82 | [-12.26, -1.38] |
| `strip_diacritics` | `S_minus_R` | `mixed_sensitive - mixed_random` | `[17, 42, 2026]` | +0.56 | 1.43 | [-2.31, +3.28] |
| `strip_diacritics` | `R_minus_C` | `mixed_random - clean_random` | `[17, 42, 2026]` | -0.75 | 1.44 | [-3.47, +2.23] |
| `strip_diacritics` | `sensitive_vs_clean_calib` | `mixed_sensitive - clean_random` | `[17, 42, 2026]` | -0.19 | 1.22 | [-2.61, +2.14] |
| `strip_diacritics` | `quant_minus_fp16` | `clean_random - fp16` | `[17, 42, 2026]` | -4.90 | 2.72 | [-10.30, +0.37] |
| `strip_diacritics` | `quant_minus_fp16` | `mixed_random - fp16` | `[17, 42, 2026]` | -5.65 | 2.78 | [-11.11, -0.37] |
| `strip_diacritics` | `quant_minus_fp16` | `mixed_sensitive - fp16` | `[17, 42, 2026]` | -5.08 | 2.72 | [-10.55, +0.19] |
| `swap_adjacent` | `S_minus_R` | `mixed_sensitive - mixed_random` | `[17, 42, 2026]` | -0.19 | 1.40 | [-2.91, +2.55] |
| `swap_adjacent` | `R_minus_C` | `mixed_random - clean_random` | `[17, 42, 2026]` | +1.52 | 1.32 | [-0.94, +4.26] |
| `swap_adjacent` | `sensitive_vs_clean_calib` | `mixed_sensitive - clean_random` | `[17, 42, 2026]` | +1.33 | 1.39 | [-1.32, +4.14] |
| `swap_adjacent` | `quant_minus_fp16` | `clean_random - fp16` | `[17, 42, 2026]` | -9.52 | 3.36 | [-16.19, -3.17] |
| `swap_adjacent` | `quant_minus_fp16` | `mixed_random - fp16` | `[17, 42, 2026]` | -8.00 | 3.40 | [-14.81, -1.69] |
| `swap_adjacent` | `quant_minus_fp16` | `mixed_sensitive - fp16` | `[17, 42, 2026]` | -8.19 | 3.47 | [-15.24, -1.55] |

## 2. Bảng đối chiếu trên tập giao 3 điều kiện (`common_3conditions`)

### Accuracy mô tả (Mean ± SD qua các seed hiện có, kèm Cluster Bootstrap CI 95%)

| Điều kiện | Cấu hình | Seeds | Đoạn văn | Số câu | Accuracy (Mean ± SD) | CI 95% |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `clean` | `fp16` | `[0]` | 97 | 175 | 72.00% | [65.54%, 78.33%] |
| `clean` | `clean_random` | `[17, 42, 2026]` | 97 | 175 | 64.57% ± 0.99% | [58.09%, 70.74%] |
| `clean` | `mixed_random` | `[17, 42, 2026]` | 97 | 175 | 64.19% ± 3.80% | [58.15%, 70.06%] |
| `clean` | `mixed_sensitive` | `[17, 42, 2026]` | 97 | 175 | 65.14% ± 0.99% | [58.76%, 71.27%] |
| `strip_diacritics` | `fp16` | `[0]` | 97 | 175 | 69.14% | [62.79%, 75.29%] |
| `strip_diacritics` | `clean_random` | `[17, 42, 2026]` | 97 | 175 | 64.19% ± 1.75% | [57.63%, 70.58%] |
| `strip_diacritics` | `mixed_random` | `[17, 42, 2026]` | 97 | 175 | 63.43% ± 3.75% | [57.11%, 69.63%] |
| `strip_diacritics` | `mixed_sensitive` | `[17, 42, 2026]` | 97 | 175 | 64.00% ± 2.06% | [57.54%, 70.43%] |
| `swap_adjacent` | `fp16` | `[0]` | 97 | 175 | 72.57% | [66.10%, 78.82%] |
| `swap_adjacent` | `clean_random` | `[17, 42, 2026]` | 97 | 175 | 63.05% ± 0.87% | [56.55%, 69.30%] |
| `swap_adjacent` | `mixed_random` | `[17, 42, 2026]` | 97 | 175 | 64.57% ± 2.62% | [57.95%, 70.95%] |
| `swap_adjacent` | `mixed_sensitive` | `[17, 42, 2026]` | 97 | 175 | 64.38% ± 1.19% | [57.63%, 70.70%] |

### Phép so sánh có ghép cặp (Paired Contrasts — đơn vị: điểm phần trăm, pp)

| Điều kiện | Phép so sánh | LHS − RHS | Seeds | Δ (pp) | Boot SE (pp) | CI 95% (pp) |
| --- | --- | --- | --- | ---: | ---: | --- |
| `clean` | `S_minus_R` | `mixed_sensitive - mixed_random` | `[17, 42, 2026]` | +0.95 | 1.23 | [-1.41, +3.30] |
| `clean` | `R_minus_C` | `mixed_random - clean_random` | `[17, 42, 2026]` | -0.38 | 1.47 | [-3.15, +2.61] |
| `clean` | `sensitive_vs_clean_calib` | `mixed_sensitive - clean_random` | `[17, 42, 2026]` | +0.57 | 1.22 | [-1.72, +3.03] |
| `clean` | `quant_minus_fp16` | `clean_random - fp16` | `[17, 42, 2026]` | -7.43 | 2.90 | [-13.22, -1.75] |
| `clean` | `quant_minus_fp16` | `mixed_random - fp16` | `[17, 42, 2026]` | -7.81 | 2.83 | [-13.37, -2.45] |
| `clean` | `quant_minus_fp16` | `mixed_sensitive - fp16` | `[17, 42, 2026]` | -6.86 | 2.87 | [-12.62, -1.36] |
| `strip_diacritics` | `S_minus_R` | `mixed_sensitive - mixed_random` | `[17, 42, 2026]` | +0.57 | 1.44 | [-2.26, +3.33] |
| `strip_diacritics` | `R_minus_C` | `mixed_random - clean_random` | `[17, 42, 2026]` | -0.76 | 1.44 | [-3.47, +2.23] |
| `strip_diacritics` | `sensitive_vs_clean_calib` | `mixed_sensitive - clean_random` | `[17, 42, 2026]` | -0.19 | 1.22 | [-2.61, +2.21] |
| `strip_diacritics` | `quant_minus_fp16` | `clean_random - fp16` | `[17, 42, 2026]` | -4.95 | 2.77 | [-10.53, +0.38] |
| `strip_diacritics` | `quant_minus_fp16` | `mixed_random - fp16` | `[17, 42, 2026]` | -5.71 | 2.84 | [-11.42, -0.19] |
| `strip_diacritics` | `quant_minus_fp16` | `mixed_sensitive - fp16` | `[17, 42, 2026]` | -5.14 | 2.77 | [-10.74, +0.19] |
| `swap_adjacent` | `S_minus_R` | `mixed_sensitive - mixed_random` | `[17, 42, 2026]` | -0.19 | 1.40 | [-2.91, +2.55] |
| `swap_adjacent` | `R_minus_C` | `mixed_random - clean_random` | `[17, 42, 2026]` | +1.52 | 1.32 | [-0.94, +4.26] |
| `swap_adjacent` | `sensitive_vs_clean_calib` | `mixed_sensitive - clean_random` | `[17, 42, 2026]` | +1.33 | 1.39 | [-1.32, +4.14] |
| `swap_adjacent` | `quant_minus_fp16` | `clean_random - fp16` | `[17, 42, 2026]` | -9.52 | 3.36 | [-16.19, -3.17] |
| `swap_adjacent` | `quant_minus_fp16` | `mixed_random - fp16` | `[17, 42, 2026]` | -8.00 | 3.40 | [-14.81, -1.69] |
| `swap_adjacent` | `quant_minus_fp16` | `mixed_sensitive - fp16` | `[17, 42, 2026]` | -8.19 | 3.47 | [-15.24, -1.55] |

## 3. Mức suy giảm do nhiễu trên tập giao 3 điều kiện (`Acc_clean - Acc_noisy`, pp)

| Cấu hình | Điều kiện nhiễu | Seeds | D (pp) | CI 95% (pp) |
| --- | --- | --- | ---: | --- |
| `fp16` | `strip_diacritics` | `[0]` | +2.86 | [-0.58, +6.63] |
| `clean_random` | `strip_diacritics` | `[17, 42, 2026]` | +0.38 | [-1.97, +2.68] |
| `mixed_random` | `strip_diacritics` | `[17, 42, 2026]` | +0.76 | [-2.33, +3.85] |
| `mixed_sensitive` | `strip_diacritics` | `[17, 42, 2026]` | +1.14 | [-0.57, +2.98] |
| `fp16` | `swap_adjacent` | `[0]` | -0.57 | [-4.62, +3.47] |
| `clean_random` | `swap_adjacent` | `[17, 42, 2026]` | +1.52 | [-1.56, +4.68] |
| `mixed_random` | `swap_adjacent` | `[17, 42, 2026]` | -0.38 | [-3.70, +2.79] |
| `mixed_sensitive` | `swap_adjacent` | `[17, 42, 2026]` | +0.76 | [-2.08, +3.62] |

_Ghi chú diễn giải (PLAN.md)_: Ba seed (`17, 42, 2026`) chỉ mô tả độ dao động thực nghiệm của chọn mẫu hiệu chuẩn, mức khái quát còn hạn chế. Mọi chênh lệch nhỏ hoặc âm đều giữ nguyên và báo cáo đầy đủ theo bằng chứng.
