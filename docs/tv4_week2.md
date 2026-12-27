# TV4 — Bàn giao tuần 2

**Cập nhật ngày 27/12/2026** · Đã đồng bộ với [dữ liệu TV2 sau phân xử](tv2_week2.md) (`frozen`) và ghép [5 nhóm câu hỏi TV4](../data/tv4/behavioral.jsonl) vào [80 đầu vào phụ](../data/tv2/week2/behavioral_inputs.jsonl). Các thống kê dưới đây dùng dự đoán FP16 tuần 1 đã lọc theo danh sách ID hiện hành. Chưa chạy lại mô hình trên GPU.

## Trạng thái và giới hạn nghiệm thu tuần 2

| Đầu việc Tuần 2 (Ngày 8–14) | Bàn giao | Trạng thái |
| --- | --- | --- |
| Phân xử nhãn `bele-e4963e8206d39259-2` trong phiếu 20 câu | [label_check_20.csv](../eval/qa/label_check_20.csv), [adjudication.json](../data/tv2/adjudication.json), [label_adjudication.md](../eval/qa/label_adjudication.md) | Đã xác nhận ánh xạ `3 -> C` đúng nguồn Belebele, giữ nguyên phiếu gốc (`label_records_sha256` khớp `version.json`) và loại đồng nhất câu lỗi khỏi cả 3 điều kiện theo `active_manifest.jsonl` (`dev` còn `177 / 177 / 175` câu) |
| Ngày 8–10: mã thống kê & paired cluster bootstrap theo đoạn văn | [stats_bootstrap.py](../eval/src/stats_bootstrap.py), [week2_dev_bootstrap.md](../eval/qa/week2_dev_bootstrap.md), `eval/results/stats/bootstrap__dev.{json,csv,md}` | Đã triển khai & kiểm chứng bằng đối chiếu vét cạn theo đoạn văn; đã chạy trên dữ liệu FP16 `dev` thật |
| Ngày 11–13: bảng kiểm chất lượng 30 lượt chạy & kiểm chứng reload | [week2_quality.py](../eval/src/week2_quality.py), [week2_run_quality.md](../eval/qa/week2_run_quality.md), `eval/results/diagnostics/week2_run_quality__full.{json,csv}` | Đã triển khai đầy đủ (hỗ trợ cả `stage=seed17` 12 lượt và `stage=full` 30 lượt + đối chiếu `progress_manifest.json` của TV3); **chờ TV3 bàn giao 9 checkpoint AWQ** |
| Ngày 11–13: ba biểu đồ thử trên `dev` có truy vết SHA-256 | [plot_results.py](../eval/src/plot_results.py), `eval/results/figures/fig{1,2,3}*__dev.png`, `figure_manifest__dev.json` | Đã sinh trên dữ liệu FP16 + benchmark T4 thật; tự động bổ sung các cột/khoảng tin cậy AWQ ngay khi có 9 checkpoint |
| Ngày 8–13: runner & notebook Kaggle chấm 9 checkpoint TV3 + reload | [eval_week2_batch.py](../eval/scripts/eval_week2_batch.py), [tv4_week2_kaggle.ipynb](../eval/notebooks/tv4_week2_kaggle.ipynb) | Đã sẵn sàng chạy trên Kaggle GPU (`--stage seed17` và `--stage full`, tự đồng bộ lại FP16 khớp Parquet SHA) |
| Ngày 14: cổng khóa protocol trước khi chạy `test` | [day14_protocol_freeze.md](../eval/qa/day14_protocol_freeze.md), `eval/results/diagnostics/day14_gate.json` | **Chưa đạt**. Đã xác minh dữ liệu TV2. Còn thiếu kết quả cho 30 lượt dev, 9 checkpoint và kiểm chứng nạp lại |

Tập `test` vẫn **khóa tuyệt đối** (`allow_test_eval: false` và `0` file kết quả `test` trong repo). Không có bất kỳ con số giả định nào cho 9 checkpoint AWQ khi TV3 chưa bàn giao.

## Phương pháp thống kê: Paired Cluster Bootstrap theo đoạn văn

Cài đặt trong [eval/src/stats_bootstrap.py](../eval/src/stats_bootstrap.py) bám sát yêu cầu mục Tuần 2–3 của `PLAN.md`:

1. **Đơn vị lấy mẫu lại (cluster resampling)**:
   - Tập `dev` sau lọc có 177 câu chuẩn thuộc 98 đoạn văn. Trong đó, 175 câu thuộc 97 đoạn có đủ ba điều kiện. Mỗi đoạn được xác định bằng `passage_id` của TV4, tương ứng `document_id` của TV2.
   - Ở mỗi lần lặp $b \in \{1, \dots, B\}$ ($B = 5.000$, `seed = 2026`), rút có hoàn lại $M$ đoạn văn $P_{i_1}, \dots, P_{i_M}$ (vector trọng số đa thức $w^{(b)} \in \mathbb{N}^M$, $\sum_m w_m^{(b)} = M$). Toàn bộ câu hỏi thuộc đoạn được rút đi cùng nhau, giữ nguyên ghép cặp từng `item_id` giữa mọi cấu hình, mọi seed và mọi điều kiện:
     $$\mathrm{Acc}_r^{(b)} = \frac{\sum_{m=1}^{M} w_m^{(b)} c_{r,m}}{\sum_{m=1}^{M} w_m^{(b)} n_m}$$
     trong đó $n_m$ là số câu của đoạn $m$ và $c_{r,m}$ là số câu trả lời đúng của lượt chạy $r$ trên đoạn $m$.
2. **Tổng hợp qua ba seed (`17, 42, 2026`) và các phép so sánh chính**:
   - Báo cáo trung bình và độ lệch chuẩn mẫu ($s$, `ddof=1` khi $\ge 2$ seed) qua các seed hiện có cho từng phương pháp `clean_random`, `mixed_random`, `mixed_sensitive`.
   - Chỉ số chính $G$ trong [kế hoạch](../PLAN.md) là trung bình của sáu hiệu S trừ R, tính riêng cho mỗi loại lỗi và seed. Mỗi hiệu dùng các ID có đủ bản chuẩn và bản lỗi tương ứng. Chỉ tính $G$ khi có đủ kết quả chính thức.
   - Chênh lệch S trừ R cho từng điều kiện $T$ được tính theo ba seed.
     $$\Delta_T = \frac{1}{3}\sum_{s\in\{17,42,2026\}}\left(\mathrm{Acc}_{S,s,T}-\mathrm{Acc}_{R,s,T}\right)$$
   - Các đối chứng gồm `mixed_random - clean_random`, `mixed_sensitive - clean_random` và `method - fp16`. Mức giảm do nhiễu trên tập giao được tính bằng `Acc_clean - Acc_noisy`. Cả ba điều kiện dùng chung một ma trận trọng số bootstrap trên 175 câu.
   - Khoảng tin cậy 95% tính theo phân vị `[2.5%, 97.5%]` của $B = 5.000$ bản sao bootstrap.
3. **Hai tập báo cáo song song**:
   - `per_condition_all` dùng toàn bộ câu hợp lệ của từng điều kiện theo `active_manifest.jsonl` (177 / 177 / 175 câu trên `dev`).
   - `common_3conditions` dùng 175 ID có đủ ba điều kiện để đối chiếu mức giảm giữa câu chuẩn, bỏ dấu và đảo ký tự.

### Kết quả bootstrap hiện có trên FP16 `dev` sau lọc ([week2_dev_bootstrap.md](../eval/qa/week2_dev_bootstrap.md))

| Tập câu | Điều kiện | Đoạn văn | Số câu | Accuracy FP16 | Cluster Bootstrap CI 95% | Mức giảm so với `clean` (CI 95%) |
| --- | --- | ---: | ---: | ---: | --- | --- |
| Đủ theo điều kiện | `clean` | 98 | 177 | 71.75% | [65.12%, 78.09%] | — |
| Đủ theo điều kiện | `strip_diacritics` | 98 | 177 | 68.93% | [62.50%, 75.28%] | — |
| Đủ theo điều kiện | `swap_adjacent` | 97 | 175 | 72.57% | [66.10%, 78.82%] | — |
| Giao 3 điều kiện | `clean` | 97 | 175 | 72.00% | [65.54%, 78.33%] | mốc 0.00 pp |
| Giao 3 điều kiện | `strip_diacritics` | 97 | 175 | 69.14% | [62.79%, 75.29%] | +2.86 pp [-0.58, +6.63] |
| Giao 3 điều kiện | `swap_adjacent` | 97 | 175 | 72.57% | [66.10%, 78.82%] | -0.57 pp [-4.62, +3.47] |

Khi dùng `--allow-historical-parquet`, bộ chấm lọc ba bảng FP16 trong `eval/results/per_item/` và đối chiếu từng câu với bản hiện hành. Có 127/177 câu chuẩn, 122/177 câu bỏ dấu và 127/175 câu đảo ký tự được dự đoán đúng. Các lượt này vẫn mang mã kiểm tra Parquet cũ. Khi có 9 checkpoint, `eval_week2_batch.py --refresh-fp16` ghi 30 lượt mới vào `eval/results/current/per_item/`.

## Bảng kiểm chất lượng lượt chạy, kiểm chứng reload và Cổng ngày 14

[eval/src/week2_quality.py](../eval/src/week2_quality.py) kiểm tra toàn diện hai giai đoạn của Tuần 2:
- **Ngày 8–10 (`--stage seed17`, 12 lượt `dev`)**: kiểm tra FP16 + 3 phương pháp ở `seed 17` trước khi TV3 chạy tiếp `seed 42, 2026`.
- **Ngày 11–14 (`--stage full`, 30 lượt `dev`)**: kiểm tra đủ `1 FP16 + 9 AWQ × 3 điều kiện`, đối chiếu chéo `quant_run_id` và `checkpoint_files_sha256` với `progress_manifest.json` của TV3, từ chối mọi lượt `synthetic_run` hoặc `trial_run`.
- **Kiểm chứng nạp lại checkpoint (`verify_reload_runs`)**: đối chiếu lượt chấm lại một phần (mặc định 50 câu `dev` trên checkpoint tải lại độc lập vào `eval/results/reload_check/`) với lượt đầy đủ trong `eval/results/current/per_item/`, yêu cầu `pred_changed == 0` và khớp tuyệt đối `quant_run_id`, `checkpoint_files_sha256`, `prompt_hash`.
- **[Cổng ngày 14](../eval/qa/day14_protocol_freeze.md)** đã đạt 3/6 điều kiện. Dữ liệu TV2 đã khóa, phiếu 20 nhãn đã phân xử và tập `test` vẫn nguyên vẹn. Ba điều kiện còn lại yêu cầu 30 lượt dev hợp lệ, 9 checkpoint AWQ khớp manifest và bằng chứng nạp lại.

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
# 1. Chạy các kiểm thử TV4 tuần 1 và tuần 2
python -X utf8 -m unittest discover -s tests -p "test_tv4*.py" -v

# 2. Xuất bảng kiểm chất lượng 30 lượt dev và kiểm tra Cổng ngày 14
python eval/src/week2_quality.py --stage full

# 3. Chạy thống kê paired cluster bootstrap và sinh 3 biểu đồ thử trên dev
python eval/src/stats_bootstrap.py --split dev --allow-historical-parquet --qa-md eval/qa/week2_dev_bootstrap.md
python eval/src/plot_results.py
```

Khi có dự đoán mới khớp Parquet hiện hành, bỏ `--allow-historical-parquet` để kiểm tra nghiêm ngặt mã SHA-256.

### Lệnh chạy trên Kaggle GPU khi TV3 bàn giao checkpoint Tuần 2

Upload gói ZIP tạo bởi `python eval/scripts/build_tv4_bundle.py --week2`, mở [eval/notebooks/tv4_week2_kaggle.ipynb](../eval/notebooks/tv4_week2_kaggle.ipynb), đặt `TV3_QUANT_DIR` trỏ tới Dataset chứa các checkpoint `<method>.seed-<seed>/checkpoint` của TV3 (`STAGE = "seed17"` ở Ngày 8–10, `STAGE = "full"` ở Ngày 11–14), chạy toàn bộ rồi tải `tv4_week2_outputs.zip` về giải nén vào repo.
