# Mẫu đo VRAM / độ trễ

- Cấu hình: `fp16`, model `Qwen/Qwen2.5-1.5B-Instruct` (`989aa7980e4cf806f80c7fef2b1adb7bc71aa306`)
- Checkpoint: `Qwen/Qwen2.5-1.5B-Instruct`; backend `transformers`; dtype `float16`
- GPU/thiết bị: `Tesla T4` (`cuda:0`); torch `2.11.0+cu130`, transformers `4.57.1`
- 20 prompt dev cố định (`item_ids` trong JSON), warm-up 3, 3 lượt đo; `prompt_hash` `2b98245bfc0132df6f332873a088ed49d2c5884ee4757d9c2ba97e5d05a1975d`
- VRAM sau khi nạp mô hình (MB): 2945.3

## Chế độ `natural` (min_new=0, max_new=16)

- Peak VRAM allocated / reserved (MB): 3018.81298828125 / 3214.0

| Lượt | TTFT TB (ms) | TTFT median (ms) | Token sinh/prompt (TB, min-max) | Tổng token | Decode (tok/s) | Throughput (tok/s) |
| ---: | ---: | ---: | --- | ---: | ---: | ---: |
| 1 | 67.79 | 67.47 | 2.00 (2-2) | 40 | 16.84 | 15.72 |
| 2 | 67.85 | 67.30 | 2.00 (2-2) | 40 | 16.51 | 15.52 |
| 3 | 67.87 | 67.49 | 2.00 (2-2) | 40 | 16.68 | 15.64 |

## Chế độ `forced` (min_new=64, max_new=64)

- Peak VRAM allocated / reserved (MB): 3018.81298828125 / 3214.0

| Lượt | TTFT TB (ms) | TTFT median (ms) | Token sinh/prompt (TB, min-max) | Tổng token | Decode (tok/s) | Throughput (tok/s) |
| ---: | ---: | ---: | --- | ---: | ---: | ---: |
| 1 | 68.57 | 67.68 | 64.00 (64-64) | 1280 | 16.94 | 16.90 |
| 2 | 69.56 | 69.12 | 64.00 (64-64) | 1280 | 16.86 | 16.81 |
| 3 | 70.36 | 69.75 | 64.00 (64-64) | 1280 | 16.84 | 16.79 |

Chế độ `natural` phản ánh tác vụ thật (ít token sinh nên tốc độ decode không đáng tin); dùng `forced` để so sánh tốc độ decode.
