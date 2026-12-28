# Sanity Check FP16 trên tập DEV

> **Bản ghi lịch sử tuần 1.** Số liệu bên dưới thuộc lượt FP16 gốc trước phân xử (`180/180/178`, `pending_independent_review`). Xem kết quả 30 lượt trên bản dữ liệu đã khóa (`177/177/175`, `frozen`) tại [week2_run_quality.md](week2_run_quality.md) và [week2_dev_bootstrap.md](week2_dev_bootstrap.md).

- Model: `Qwen/Qwen2.5-1.5B-Instruct` (`989aa7980e4cf806f80c7fef2b1adb7bc71aa306`)
- `prompt_hash`: `2b98245bfc0132df6f332873a088ed49d2c5884ee4757d9c2ba97e5d05a1975d`
- Dữ liệu TV2: bản v1 (`pending_independent_review`, chưa khóa — sẽ chạy lại khi TV2 đóng băng)
- Ngưỡng kiểm tra (> ngẫu nhiên 25%): `35%`

- GPU: `Tesla T4`, dtype `float16`, padding `left`, batch `8`

## Kết quả từng điều kiện trên DEV

| Điều kiện | Số câu | Accuracy | Hơn 25% | Số câu bị cắt | Peak VRAM (MB) | Thời gian (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `clean` | 180 | 71.67% | +46.67pp | 0 | 3252.1 | 10.709 |
| `strip_diacritics` | 180 | 68.89% | +43.89pp | 0 | 3252.6 | 11.029 |
| `swap_adjacent` | 178 | 72.47% | +47.47pp | 0 | 3256.1 | 11.251 |

## Phân bố nhãn dự đoán vs nhãn chuẩn (DEV)

### Điều kiện `clean` (n=180)

| Nhãn | Dự đoán (pred) | Chuẩn (answer) |
| --- | ---: | ---: |
| A | 52 | 47 |
| B | 42 | 41 |
| C | 34 | 45 |
| D | 52 | 47 |

### Điều kiện `strip_diacritics` (n=180)

| Nhãn | Dự đoán (pred) | Chuẩn (answer) |
| --- | ---: | ---: |
| A | 52 | 47 |
| B | 43 | 41 |
| C | 35 | 45 |
| D | 50 | 47 |

### Điều kiện `swap_adjacent` (n=178)

| Nhãn | Dự đoán (pred) | Chuẩn (answer) |
| --- | ---: | ---: |
| A | 49 | 47 |
| B | 42 | 40 |
| C | 33 | 45 |
| D | 54 | 46 |

## Quy trình debug nếu accuracy gần 25% (CHỈ trên DEV, tuyệt đối không xem TEST)

1. `(a)` Kiểm tra chat template / `add_generation_prompt=True` (`eval/src/prompt.py`).
2. `(b)` Kiểm tra token nhãn A/B/C/D có khoảng trắng đầu hay không (`eval/qa/label_token_check.md`).
3. `(c)` Kiểm tra ánh xạ `correct_answer_num` (1–4) sang A–D (`eval/src/data_belebele.py`).
4. `(d)` Kiểm tra `truncated` / `max_input_tokens`.
5. `(e)` Kiểm tra phân bố `pred` có bị lệch về một nhãn duy nhất không.
6. Nếu vẫn thấp sau khi sửa (a)–(e): thông báo **TV3** cân nhắc `Qwen2.5-3B-Instruct` và ghi hạn chế.
