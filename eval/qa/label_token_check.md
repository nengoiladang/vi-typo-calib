# Kiểm tra token nhãn A/B/C/D

Bảng sinh từ code (`python eval/src/prompt.py --inspect-labels`), không nhập tay.

- Model: `Qwen/Qwen2.5-1.5B-Instruct`, revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`
- Tokenizer: `Qwen2TokenizerFast`, SHA-256 chat template: `cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f`
- `prompt_hash`: `2b98245bfc0132df6f332873a088ed49d2c5884ee4757d9c2ba97e5d05a1975d`
- `label_prefix` đang dùng trong `eval.yaml`: `''`
- Quy tắc nhãn đa token: `sum_log_prob` (áp dụng cho cả 4 nhãn)

## Mã hóa nhãn

| Biến thể | Chuỗi | Nhãn | Số token | Đơn/đa | Token ID | Token |
| --- | --- | --- | ---: | --- | --- | --- |
| không khoảng trắng đầu | `'A'` | A | 1 | đơn | `[32]` | `['A']` |
| không khoảng trắng đầu | `'B'` | B | 1 | đơn | `[33]` | `['B']` |
| không khoảng trắng đầu | `'C'` | C | 1 | đơn | `[34]` | `['C']` |
| không khoảng trắng đầu | `'D'` | D | 1 | đơn | `[35]` | `['D']` |
| có khoảng trắng đầu | `' A'` | A | 1 | đơn | `[362]` | `['ĠA']` |
| có khoảng trắng đầu | `' B'` | B | 1 | đơn | `[425]` | `['ĠB']` |
| có khoảng trắng đầu | `' C'` | C | 1 | đơn | `[356]` | `['ĠC']` |
| có khoảng trắng đầu | `' D'` | D | 1 | đơn | `[422]` | `['ĠD']` |

## Token mà mô hình thực sự dự đoán ngay sau generation prompt (câu DEV, top-5)

| item_id | top-5 (token: xác suất) | token top-1 là nhãn? |
| --- | --- | --- |
| bele-013aa67401b5daa9-1 | `'C'`: 0.9980, `'D'`: 0.0016, `'B'`: 0.0002, `'A'`: 0.0002, `'ÄĲ'`: 0.0000 | có |
| bele-06c09c461e5cb423-1 | `'D'`: 0.9999, `'B'`: 0.0001, `'C'`: 0.0000, `'A'`: 0.0000, `'ÄĲ'`: 0.0000 | có |
| bele-06c09c461e5cb423-2 | `'B'`: 0.9615, `'A'`: 0.0324, `'C'`: 0.0051, `'D'`: 0.0009, `'BC'`: 0.0000 | có |
| bele-086c5fae7b388e7a-1 | `'B'`: 0.9986, `'D'`: 0.0011, `'C'`: 0.0002, `'A'`: 0.0001, `'ÄĲ'`: 0.0000 | có |
| bele-086c5fae7b388e7a-2 | `'C'`: 0.9978, `'B'`: 0.0020, `'D'`: 0.0001, `'A'`: 0.0000, `'ÄĲ'`: 0.0000 | có |
| bele-0e3f53de0cd33ec7-1 | `'C'`: 0.5759, `'B'`: 0.4214, `'D'`: 0.0024, `'A'`: 0.0003, `'ÄĲ'`: 0.0000 | có |
| bele-0e3f53de0cd33ec7-2 | `'A'`: 1.0000, `'D'`: 0.0000, `'C'`: 0.0000, `'B'`: 0.0000, `'ÄĲ'`: 0.0000 | có |
| bele-0ed6b83d6507a694-1 | `'D'`: 0.9963, `'B'`: 0.0029, `'A'`: 0.0005, `'C'`: 0.0003, `'E'`: 0.0000 | có |

Số câu dò: 8; top-1 là một trong 4 nhãn: 8/8.
