# Biên bản kiểm tra Cổng Ngày 14 (Protocol Freeze trước khi mở `test`)

- **Trạng thái cổng ngày 14**: **CHƯA ĐẠT — GIỮ KHÓA TẬP TEST (`allow_test_eval: false`)**

## 1. Bảng kiểm 6 điều kiện bắt buộc

| Hạng mục cổng ngày 14 | Đạt? | Chi tiết thực tế |
| --- | --- | --- |
| `1_tv2_data_frozen_and_reviewed` | ĐẠT | tv2_status=frozen, unresolved_pairs=0 |
| `2_label_check_20_adjudicated` | ĐẠT | reviewed=20/20, excluded=['bele-e4963e8206d39259-2'], unresolved=[], checksum_ok=True, doc=True |
| `3_all_30_dev_runs_valid` | CHƯA | valid=0/30 (synthetic=False) |
| `4_nine_distinct_awq_checkpoints` | CHƯA | distinct_quant_run_ids=0/9, manifests=0/9 |
| `5_partial_reload_reproducibility` | CHƯA | quant_reload_verified=0 |
| `6_test_split_untouched_before_freeze` | ĐẠT | allow_test_eval=False, test_outputs_present=False |

## 2. Thông số Protocol khóa cố định cho lần chạy `test` ở Tuần 3

- **Model & Revision**: `Qwen/Qwen2.5-1.5B-Instruct@989aa7980e4cf806f80c7fef2b1adb7bc71aa306`
- **Prompt hash cố định**: `2b98245bfc0132df6f332873a088ed49d2c5884ee4757d9c2ba97e5d05a1975d`
- **Parquet dữ liệu chuẩn hóa SHA-256**: `1a4acbe69b3dfe3f38840d056b52666804d5ea49353c664835148424d333d267`
- **Nguồn `data/tv2/test.jsonl` SHA-256**: `1811fac343057686d99680f91447a38ae17ddf537fb3637b56bdd8cfe4df92ae`
- **Nguồn `data/tv2/test_manifest.jsonl` SHA-256**: `9f4d20bbc195bf02874388ae82cacbb633493222e0890ec8ddf55b7a43496025`
- **Cấu hình đánh giá**: `['fp16', 'clean_random', 'mixed_random', 'mixed_sensitive']` × seeds `[17, 42, 2026]` × điều kiện `['clean', 'strip_diacritics', 'swap_adjacent']`
- **Quy trình thống kê**: `paired_cluster_bootstrap_by_passage_id` (`B=5000`, `seed=2026`, CI 95%)
