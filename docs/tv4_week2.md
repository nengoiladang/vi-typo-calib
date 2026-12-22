# TV4 — Bàn giao tuần 2

Ngày cập nhật: **22/12/2026** (đồng bộ `main` `bf65290` / `frozen_candidate`). Phạm vi theo [PLAN.md](../PLAN.md) (Tuần 2, ngày 8–14): kiểm tra chất lượng lượt chạy trên `dev`, cài đặt thống kê **paired cluster bootstrap theo đoạn văn**, kiểm chứng chạy lại một phần trên checkpoint đã tải lại, xuất ba biểu đồ thử trên `dev` và lập cổng kiểm tra khóa protocol ngày 14 trước khi mở `test`.

## Trạng thái và giới hạn nghiệm thu tuần 2

| Đầu việc Tuần 2 (Ngày 8–14) | Bàn giao | Trạng thái |
| --- | --- | --- |
| Phân xử nhãn `bele-e4963e8206d39259-2` trong phiếu 20 câu | [label_check_20.csv](../eval/qa/label_check_20.csv), [adjudication.json](../data/tv2/adjudication.json), [label_adjudication.md](../eval/qa/label_adjudication.md) | Đã hoàn thành; xác nhận ánh xạ `3 -> C` đúng nguồn Belebele, giữ nguyên phiếu gốc (`label_records_sha256` khớp `version.json`) và loại đồng nhất câu lỗi khỏi cả 3 điều kiện theo `active_manifest.jsonl` (`dev` còn `179 / 179 / 177` câu) |
| Ngày 8–10: mã thống kê & paired cluster bootstrap theo đoạn văn | [stats_bootstrap.py](../eval/src/stats_bootstrap.py), [week2_dev_bootstrap.md](../eval/qa/week2_dev_bootstrap.md), `eval/results/stats/bootstrap__dev.{json,csv,md}` | Đã triển khai & kiểm chứng bằng đối chiếu vét cạn theo đoạn văn; đã chạy trên dữ liệu FP16 `dev` thật |
| Ngày 11–13: bảng kiểm chất lượng 30 lượt chạy & kiểm chứng reload | [week2_quality.py](../eval/src/week2_quality.py), [week2_run_quality.md](../eval/qa/week2_run_quality.md), `eval/results/diagnostics/week2_run_quality__full.{json,csv}` | Đã triển khai đầy đủ (hỗ trợ cả `stage=seed17` 12 lượt và `stage=full` 30 lượt + đối chiếu `progress_manifest.json` của TV3); **chờ TV3 bàn giao 9 checkpoint AWQ** |
| Ngày 11–13: ba biểu đồ thử trên `dev` có truy vết SHA-256 | [plot_results.py](../eval/src/plot_results.py), `eval/results/figures/fig{1,2,3}*__dev.png`, `figure_manifest__dev.json` | Đã sinh trên dữ liệu FP16 + benchmark T4 thật; tự động bổ sung các cột/khoảng tin cậy AWQ ngay khi có 9 checkpoint |
| Ngày 8–13: runner & notebook Kaggle chấm 9 checkpoint TV3 + reload | [eval_week2_batch.py](../eval/scripts/eval_week2_batch.py), [tv4_week2_kaggle.ipynb](../eval/notebooks/tv4_week2_kaggle.ipynb) | Đã sẵn sàng chạy trên Kaggle GPU (`--stage seed17` và `--stage full`, tự đồng bộ lại FP16 khớp Parquet SHA) |
| Ngày 14: cổng khóa protocol trước khi chạy `test` | [day14_protocol_freeze.md](../eval/qa/day14_protocol_freeze.md), `eval/results/diagnostics/day14_gate.json` | Đã thiết lập tự động 6 cổng kiểm tra; hiện báo **CHƯA ĐẠT** trung thực (giữ `allow_test_eval: false`) cho đến khi dữ liệu TV2 đóng băng và đủ 9 checkpoint TV3 |

Tập `test` vẫn **khóa tuyệt đối** (`allow_test_eval: false` và `0` file kết quả `test` trong repo). Không có bất kỳ con số giả định nào cho 9 checkpoint AWQ khi TV3 chưa bàn giao.

## Phương pháp thống kê: Paired Cluster Bootstrap theo đoạn văn

Cài đặt trong [eval/src/stats_bootstrap.py](../eval/src/stats_bootstrap.py) bám sát yêu cầu mục Tuần 2–3 của `PLAN.md`:

1. **Đơn vị lấy mẫu lại (cluster resampling)**:
   - Belebele ghép nhiều câu hỏi trên cùng một đoạn văn gốc (`passage_id` / `document_id`: `dev` sau lọc theo `active_manifest.jsonl` có $M = 98$ đoạn cho 179 câu; tập giao 3 điều kiện có $M = 97$ đoạn cho 177 câu).
   - Ở mỗi lần lặp $b \in \{1, \dots, B\}$ ($B = 10.000$, `seed = 2026`), rút có hoàn lại $M$ đoạn văn $P_{i_1}, \dots, P_{i_M}$ (vector trọng số đa thức $w^{(b)} \in \mathbb{N}^M$, $\sum_m w_m^{(b)} = M$). Toàn bộ câu hỏi thuộc đoạn được rút đi cùng nhau, giữ nguyên ghép cặp từng `item_id` giữa mọi cấu hình, mọi seed và mọi điều kiện:
     $$\mathrm{Acc}_r^{(b)} = \frac{\sum_{m=1}^{M} w_m^{(b)} c_{r,m}}{\sum_{m=1}^{M} w_m^{(b)} n_m}$$
     trong đó $n_m$ là số câu của đoạn $m$ và $c_{r,m}$ là số câu trả lời đúng của lượt chạy $r$ trên đoạn $m$.
2. **Tổng hợp qua ba seed (`17, 42, 2026`) và các phép so sánh chính**:
   - Báo cáo trung bình và độ lệch chuẩn mẫu ($s$, `ddof=1` khi $\ge 2$ seed) qua các seed hiện có cho từng phương pháp `clean_random`, `mixed_random`, `mixed_sensitive`.
   - Phép so sánh trung tâm (**RQ3**):
     $$\Delta_{\mathrm{RQ3}} = \frac{1}{|S|} \sum_{s \in S} \left(\mathrm{Acc}_{\text{mixed\_sensitive}, s} - \mathrm{Acc}_{\text{mixed\_random}, s}\right)$$
   - Các phép so sánh đối chứng: **RQ2** (`mixed_random - clean_random`), `mixed_sensitive - clean_random`, **RQ1** (`method - fp16`), và mức suy giảm do nhiễu trên tập giao 3 điều kiện (`Acc_noisy - Acc_clean`, 177 câu trên `dev` dùng chung một ma trận trọng số bootstrap $W$ để bảo toàn ghép cặp xuyên điều kiện).
   - Khoảng tin cậy 95% tính theo phân vị `[2.5%, 97.5%]` của $B = 10.000$ bản sao bootstrap.
3. **Hai tập báo cáo song song**:
   - `per_condition_all`: toàn bộ câu hợp lệ của từng điều kiện theo `active_manifest.jsonl` (`179 / 179 / 177` trên `dev`).
   - `common_3conditions`: giao `item_id` có đủ cả ba điều kiện (`177` câu trên `dev`), đảm bảo công bằng khi đối chiếu mức suy giảm giữa chuẩn, bỏ dấu và đảo ký tự.

### Kết quả bootstrap hiện có trên FP16 `dev` sau lọc ([week2_dev_bootstrap.md](../eval/qa/week2_dev_bootstrap.md))

| Tập câu | Điều kiện | Đoạn văn | Số câu | Accuracy FP16 | Cluster Bootstrap CI 95% | Δ so với `clean` (CI 95%) |
| --- | --- | ---: | ---: | ---: | --- | --- |
| Đủ theo điều kiện | `clean` | 98 | 179 | 72.07% | [65.56%, 78.33%] | — |
| Đủ theo điều kiện | `strip_diacritics` | 98 | 179 | 69.27% | [63.04%, 75.42%] | — |
| Đủ theo điều kiện | `swap_adjacent` | 97 | 177 | 72.88% | [66.48%, 78.98%] | — |
| Giao 3 điều kiện | `clean` | 97 | 177 | 72.32% | [65.90%, 78.53%] | mốc 0.00pp |
| Giao 3 điều kiện | `strip_diacritics` | 97 | 177 | 69.49% | [63.28%, 75.56%] | -2.82pp [-6.49, +0.58] |
| Giao 3 điều kiện | `swap_adjacent` | 97 | 177 | 72.88% | [66.48%, 78.98%] | +0.56pp [-3.41, +4.57] |

*(Lưu ý truy vết: 3 bảng FP16 lịch sử trong `eval/results/per_item/` được lọc về đúng `179 / 179 / 177` ID của `active_manifest.jsonl` khi chạy với `--allow-historical-parquet`, khớp 100% với [week1_review.md](week1_review.md). Khi chấm 9 checkpoint của TV3, `eval_week2_batch.py --refresh-fp16` ghi trọn bộ 30 lượt chạy mới khớp Parquet SHA vào `eval/results/current/per_item/`.)*

## Bảng kiểm chất lượng lượt chạy, kiểm chứng reload và Cổng ngày 14

[eval/src/week2_quality.py](../eval/src/week2_quality.py) kiểm tra toàn diện hai giai đoạn của Tuần 2:
- **Ngày 8–10 (`--stage seed17`, 12 lượt `dev`)**: kiểm tra FP16 + 3 phương pháp ở `seed 17` trước khi TV3 chạy tiếp `seed 42, 2026`.
- **Ngày 11–14 (`--stage full`, 30 lượt `dev`)**: kiểm tra đủ `1 FP16 + 9 AWQ × 3 điều kiện`, đối chiếu chéo `quant_run_id` và `checkpoint_files_sha256` với `progress_manifest.json` của TV3, từ chối mọi lượt `synthetic_run` hoặc `trial_run`.
- **Kiểm chứng nạp lại checkpoint (`verify_reload_runs`)**: đối chiếu lượt chấm lại một phần (mặc định 50 câu `dev` trên checkpoint tải lại độc lập vào `eval/results/reload_check/`) với lượt đầy đủ trong `eval/results/current/per_item/`, yêu cầu `pred_changed == 0` và khớp tuyệt đối `quant_run_id`, `checkpoint_files_sha256`, `prompt_hash`.
- **Cổng ngày 14 ([day14_protocol_freeze.md](../eval/qa/day14_protocol_freeze.md))**: kiểm tra tự động 6 điều kiện trước khi cho phép mở `test` ở Tuần 3. Hiện tại đạt **2/6** cổng (`2_label_check_20_adjudicated` và `6_test_split_untouched_before_freeze`), còn 4 cổng chờ dữ liệu đóng băng từ TV1+TV2 và 9 checkpoint từ TV3.

## Ba biểu đồ thử trên `dev` và truy vết nguồn log

Sinh bởi [eval/src/plot_results.py](../eval/src/plot_results.py) vào `eval/results/figures/` kèm [figure_manifest__dev.json](../eval/results/figures/figure_manifest__dev.json) ghi SHA-256 của từng file log đầu vào và từng ảnh PNG đầu ra:
1. `fig1_accuracy_by_condition__dev.png`: Accuracy theo 3 điều kiện đầu vào (vẽ thanh `mean ± SD` và chấm từng seed, kèm mốc ngẫu nhiên 25%).
2. `fig2_method_contrasts_ci95__dev.png`: Chênh lệch trung bình qua seed kèm thanh sai số CI 95% của RQ3 (`mixed_sensitive - mixed_random`) và RQ2 (`mixed_random - clean_random`).
3. `fig3_cost_and_resources__dev.png`: Bộ nhớ GPU (sau nạp & peak allocated), độ trễ TTFT / tốc độ decode 64 token từ `bench__*.json`, và tổng thời gian chạy từ metadata của TV1/TV3/TV4.

## Bộ kiểm thử tự động và cách chạy lại

Bộ test mới [tests/test_tv4_week2.py](../tests/test_tv4_week2.py) kiểm chứng:
- Kết quả bootstrap ma trận khớp chính xác đến $10^{-12}$ với thuật toán vét cạn lấy mẫu lại từng danh sách đoạn văn.
- Hai cấu hình giống nhau cho $\Delta = 0$, CI 95% $= [0, 0]$; khi các câu trong cùng đoạn văn có tương quan, sai số chuẩn của cluster bootstrap lớn hơn bootstrap độc lập từng câu.
- Từ chối chạy trên `test` khi chưa mở khóa và từ chối `trial_run` trong thống kê chính.
- Ma trận 30 lượt, phát hiện sai lệch khi sửa dự đoán reload, kiểm tra 6 điều kiện Cổng ngày 14, kiểm tra header PNG & SHA-256 của 3 biểu đồ và kiểm tra cú pháp AST cho [tv4_week2_kaggle.ipynb](../eval/notebooks/tv4_week2_kaggle.ipynb).

### Lệnh chạy cục bộ (CPU)

```powershell
# 1. Chạy toàn bộ unit test của TV4 (Tuần 1 + Tuần 2: 23 tests)
python -m unittest tests/test_tv4_eval.py tests/test_tv4_week2.py -v

# 2. Xuất bảng kiểm chất lượng 30 lượt dev và kiểm tra Cổng ngày 14
python eval/src/week2_quality.py --stage full

# 3. Chạy thống kê paired cluster bootstrap và sinh 3 biểu đồ thử trên dev
python eval/src/stats_bootstrap.py --split dev --qa-md eval/qa/week2_dev_bootstrap.md
python eval/src/plot_results.py
```

*(Khi chưa chạy lại 3 lượt FP16 đồng bộ Parquet mới, thêm `--allow-historical-parquet` vào `stats_bootstrap.py` để xem mốc FP16 lịch sử.)*

### Lệnh chạy trên Kaggle GPU khi TV3 bàn giao checkpoint Tuần 2

Upload gói ZIP tạo bởi `python eval/scripts/build_tv4_bundle.py`, mở [eval/notebooks/tv4_week2_kaggle.ipynb](../eval/notebooks/tv4_week2_kaggle.ipynb), đặt `TV3_QUANT_DIR` trỏ tới Dataset chứa các checkpoint `<method>.seed-<seed>/checkpoint` của TV3 (`STAGE = "seed17"` ở Ngày 8–10, `STAGE = "full"` ở Ngày 11–14), chạy toàn bộ rồi tải `tv4_week2_outputs.zip` về giải nén vào repo.
