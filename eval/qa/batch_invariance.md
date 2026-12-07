# Kiểm tra tính độc lập theo Batch Size & Padding

- Model: `Qwen/Qwen2.5-1.5B-Instruct` (`989aa7980e4cf806f80c7fef2b1adb7bc71aa306`)
- `prompt_hash`: `2b98245bfc0132df6f332873a088ed49d2c5884ee4757d9c2ba97e5d05a1975d`

- GPU: `Tesla T4`, dtype `float16`, torch `2.11.0+cu130`, `synthetic_run=False`
- Nguồn: `eval/results/diagnostics/batch_invariance__fp16.json`

| Phép so sánh | Số câu DEV | Padding | Dtype | max \|Δ logp\| | mean \|Δ logp\| | Số câu đổi nhãn |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| batch 1 vs 8 | 50 | `left` | `float16` | `7.736e-02` | `1.295e-02` | 0/50 |
| padding `left` vs `right` (batch 8) | 50 | `left` vs `right` | `float16` | `9.288e-02` | `1.038e-02` | 0/50 |
