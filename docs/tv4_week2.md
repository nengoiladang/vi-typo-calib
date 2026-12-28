# TV4 · Bàn giao tuần 2 sau Kaggle

**Đã hoàn thành công việc tuần 2 của TV4 ngày 28/12/2026.** Đủ 30 lượt dev, [kiểm chứng độc lập S17](#kiem-chung) đạt và [cổng kỹ thuật ngày 14](../eval/qa/day14_protocol_freeze.md) đạt 6/6. Nhóm có thể chuẩn bị tuần 3. [Giao thức chung](../eval/qa/day14_team_decision.md) đã chốt. Giữ dữ liệu đã phân xử ngày 27/12. Test vẫn khóa trong khi chờ quyết định cho phép chạy.

## Kết quả chính trên dev

**G = +0,19 điểm phần trăm, CI 95% [−1,94, +2,32].** Kết quả dev chưa đủ để kết luận chọn theo độ nhạy cải thiện độ chính xác trên câu nhiễu. S kém R ở seed 17 và 42, hơn R ở seed 2026. Độ lệch chuẩn giữa ba seed là 3,60 điểm phần trăm. Giữ cả ba seed và giao thức theo [PLAN](../PLAN.md).

| Cấu hình | Chuẩn, 177 câu | Mất dấu, 177 câu | Đảo ký tự, 175 câu |
|---|---:|---:|---:|
| F · FP16 tham chiếu | 71,75% | 68,93% | 72,57% |
| C · AWQ, mẫu chuẩn ngẫu nhiên | 64,41% | 64,03% | 63,05% |
| R · AWQ, mẫu hỗn hợp ngẫu nhiên | 64,03% | 63,28% | 64,57% |
| S · AWQ, mẫu hỗn hợp theo độ nhạy | 64,97% | 63,84% | 64,38% |

F là một lượt tham chiếu chung cho mỗi điều kiện. Các hàng AWQ là trung bình ba seed. F cao hơn cả ba phương pháp AWQ trên mọi điều kiện. Các log ghi F ở FP16 và tham số dấu phẩy động của bản W4A16 khi nạp ở BF16. Khi so F với AWQ cần lưu ý đồng thời hai thay đổi này.

| Câu hỏi | Quan sát trên dev | Diễn giải |
|---|---|---|
| H1a · Biên nhãn đúng của F | Mất dấu làm giảm trung bình 0,410 đơn vị log-xác suất, CI 95% [0,199, 0,654]. Với 103/177 câu, biên giảm nhưng đáp án giữ nguyên. | Dấu hiệu nhất quán với H1a. Chỉ nhìn accuracy sẽ bỏ sót nhiều thay đổi về điểm. |
| H1b · TIR và giảm biên | Spearman 0,004 khi mất dấu và 0,023 khi đảo ký tự. Hai khoảng tin cậy đều chứa 0. | Chưa thấy mối liên hệ đơn điệu rõ ràng. TIR chỉ tính token của câu hỏi. |
| H2 · D của C trừ D của F | −2,45 điểm khi mất dấu và +2,10 điểm khi đảo ký tự. Hai CI 95% đều chứa 0. | Mức giảm do nhiễu chưa cho thấy một chiều nhất quán. D là accuracy chuẩn trừ accuracy nhiễu trên cùng ID. |
| H3 · S so với R | G theo seed 17, 42, 2026 lần lượt −1,14, −2,56, +4,26 điểm. Bằng cách lấy D của R trừ D của S, B đạt −0,38 điểm khi mất dấu và −1,14 điểm khi đảo ký tự. | CI của G và cả hai B đều chứa 0. [CT08](tv3_week2.md) chỉ mô tả độ gần của kích hoạt. |

Một ví dụ cho thấy vì sao cần báo bảng chuyển đáp án. Khi đảo ký tự, F tăng từ 126 lên 127 câu đúng trên 175 cặp. Có sáu câu đúng thành sai và bảy câu sai thành đúng. Mức tăng ròng một câu che khuất 13 lần đổi đáp án.

### Vì sao cần xem riêng từng seed

[Bảng giao ID của TV1](../eval/results/current/tv1_overlap.csv) cho thấy R và S cùng dùng toàn bộ phần chuẩn theo seed, lần lượt 79, 80 và 81 chuỗi. Phần mất dấu chỉ trùng 2, 4 và 2 ID. Phần đảo ký tự trùng 2 ID ở mỗi seed. Mỗi nhóm nhiễu đều dùng 16.384 token.

Từ [thống kê chọn mẫu](../eval/results/current/tv1_selections.csv), bảng dưới lấy trung bình đều qua ba seed. Điểm nhạy cao hơn ở S đúng như thiết kế. Độ dài trung bình và số chuỗi vẫn có thể khác dù cùng ngân sách token.

| Lỗi | Token hữu ích mỗi chuỗi R / S | Mật độ sửa R / S | Điểm nhạy trung bình R / S |
|---|---:|---:|---:|
| Mất dấu | 420,1 / 399,8 | 10,05% / 10,06% | 0,0311 / 0,0998 |
| Đảo ký tự | 406,3 / 413,1 | 5,05% / 5,09% | 0,0078 / 0,0328 |

Biên nhãn đúng trung bình trên câu nhiễu của S trừ R theo seed 17, 42, 2026 lần lượt là −0,140, +0,047, +0,177 khi mất dấu và −0,149, +0,062, +0,104 khi đảo ký tự. Ở seed 42, S có biên trung bình cao hơn nhưng trả lời đúng ít câu hơn ở cả hai lỗi. Cần báo đồng thời hai thước đo. Chi phí chấm điểm nhạy trên 1.000 đoạn là 344,31 giây, dùng chung cho các seed.

### Bằng chứng và biểu đồ

- [Bảng từng lượt](../eval/qa/week2_run_quality.md) và [5.290 dự đoán có bốn log-xác suất](../eval/results/current/per_item/).
- [Bảng ghép 3.520 cặp](../eval/results/stats/pairs__dev.csv) gồm ID đoạn, ID câu, TIR, biên nhãn đúng, khoảng cách hai điểm cao nhất và loại chuyển đáp án.
- [Thống kê, CI và bảng chuyển đáp án](../eval/qa/week2_dev_bootstrap.md), [JSON](../eval/results/stats/bootstrap__dev.json), [CSV](../eval/results/stats/bootstrap__dev.csv) và [đối chiếu TV1](../eval/results/current/rs_dev.json).
- [Độ chính xác](../eval/results/figures/fig1_accuracy_by_condition__dev.png), [chênh lệch ghép cặp](../eval/results/figures/fig2_method_contrasts_ci95__dev.png), [chi phí GPU](../eval/results/figures/fig3_cost_and_resources__dev.png) và [mã kiểm tra nguồn](../eval/results/figures/figure_manifest__dev.json). Chi phí gồm thời gian AWQ, chấm dev, điểm nhạy và đỉnh VRAM. TTFT và tốc độ giải mã của các checkpoint chính cần đo theo lịch tuần 3.

![Chênh lệch ghép cặp và khoảng tin cậy trên dev](../eval/results/figures/fig2_method_contrasts_ci95__dev.png)

## Đối chiếu TV1, TV2 và TV3

| Mốc | Bằng chứng |
|---|---|
| Ngày 8–9 | Kiểm tra [phiếu 20 nhãn](../eval/qa/label_check_20.csv) và [loại câu mơ hồ](../eval/qa/label_adjudication.md). Dữ liệu TV2 đã khóa. Khi báo cáo, cần nêu rõ hai phiếu kiểm nghĩa dùng chung nguồn đánh giá. F dùng lại 529 dự đoán tuần 1 sau lọc theo ID. |
| Ngày 10–12 | Đối chiếu lần lượt 300/300, 516/516 và 732/732 phép kiểm ở các mốc 12, 21 và 30 lượt. [Năm nhóm TV4](../data/tv4/behavioral.jsonl) đã ghép vào [80 đầu vào phụ](../data/tv2/week2/behavioral_inputs.jsonl). Bộ INV/DIR phân tích riêng với F, C17, R17, S17 và loại khỏi G. |
| Ngày 13 | Chín manifest khớp TV1/TV2. Kiểm lại 27 mã thực thi, chín mã lượt AWQ, chín SHA-256 trọng số phân biệt do TV3 báo cáo và 18 phép so sánh CT08. G của TV4 khớp TV1 đến sai số làm tròn. [Biên bản nhập](../eval/results/current/review.json). |
| Ngày 14 | [Bản kỹ thuật](../eval/results/diagnostics/day14_gate.json) ghi prompt, quy tắc xử lý hòa, mẫu số, seed bootstrap và kế hoạch biểu đồ. [Quyết định ngày 14](../eval/qa/day14_team_decision.md) chốt phương pháp và tách riêng quyền mở test. |

**Nguồn dữ liệu.** Bản gốc `tv3_week2_reports.zip` có SHA-256 `e4ba7a43541a5e82991475bd698c79de83d9950d5563ad1147342e33c274533d`. [Mã kiểm tra](../eval/scripts/review_tv3.py) giữ nguyên byte CSV và JSONL. Bộ chấm cũ lưu mã thực thi nhưng bỏ sót seed hiệu chuẩn, mã tệp checkpoint, tên lớp và mã từ vựng tokenizer trong metadata. Chỉ bổ sung bốn trường này vào bản phân tích sau khi tái tạo đúng từng `execution_sha256`. Mỗi bản lưu cả `source_meta_sha256`. Mã nguồn [run_eval.py](../eval/src/run_eval.py) đã ghi trực tiếp các trường này cho các lần chạy mới.

**Quy tắc chấm.** Dùng prompt `belebele-vi-mc-v1`, nhãn A–D, FP32 khi tính log-xác suất và nhãn đầu tiên khi hòa. Kiểm lại độ dài của toàn bộ 5.290 prompt. Dài nhất 534 token, không có prompt bị cắt. Có 30 trường hợp hòa điểm cao nhất, gồm 8 chuẩn, 10 mất dấu và 12 đảo ký tự. Cả 30 đều theo đúng quy tắc.

**Ghép cặp và bootstrap.** [Mã CT09–10](../eval/src/paired_metrics.py) ghép theo ID câu, xác nhận đoạn và nhãn. Mỗi lần lấy mẫu có hoàn lại 98 đoạn, giữ các câu, điều kiện, cấu hình và seed cùng nhau. Nếu một đoạn được rút lặp, số câu đúng và số câu hợp lệ cùng được nhân với số lần xuất hiện. Tính lại accuracy từng lỗi, rồi lấy trung bình đều S trừ R trên hai lỗi và ba seed để có G. Khoảng tin cậy dùng phân vị 2,5% và 97,5% sau 5.000 lần, seed 2026. Khoảng này phản ánh bất định theo đoạn văn với ba seed đã chạy. Bảng so chéo ba điều kiện dùng riêng 175 ID chung của 97 đoạn.

<a id="kiem-chung"></a>
## Kiểm chứng S17 trên Kaggle

Ngày 28/12/2026 theo giờ Việt Nam, TV4 dùng một tiến trình mới nạp `mixed_sensitive.seed-17` từ Output TV3 trên Tesla T4. Mô hình chấm 7 batch, mỗi batch 8 câu, không tiếp tục từ dự đoán cũ. Thời gian chấm là 21,731 giây. Đỉnh VRAM do PyTorch cấp phát là 3.232,2 MiB.

| Kiểm tra lại trên CPU | Kết quả |
|---|---|
| Tệp và nguồn chạy | [Bản ghi nhập](../eval/results/reload_check/import.json) lưu SHA-256 của ZIP, tệp gốc và bộ chấm. Tái tạo đúng mã thực thi, đúng revision, cấu hình, tokenizer và prompt. |
| Trọng số và tệp đi kèm | [Bảng kiểm Kaggle](../eval/results/reload_check/checkpoint_audit.json) khớp đủ 81 mã tệp của 9 checkpoint. TV4 chỉ nạp S17 để chấm lại. |
| Dữ liệu | Đúng 56 ID đầu tiên của `clean/dev` thuộc 32 đoạn, không cắt prompt. CSV khớp JSONL. |
| Dự đoán | [Kết quả kiểm tra](../eval/results/diagnostics/reload_verification.json) có 0/56 đáp án đổi và 224/224 điểm log-xác suất trùng nhau. Sai lệch tuyệt đối lớn nhất bằng 0, ngưỡng 0,01. |

Cả hai lượt đều đúng 34/56 câu trên cùng mẫu (60,71%). Accuracy của lượt đầy đủ là 113/177 (63,84%). Hai tỷ lệ dùng mẫu số khác nhau. Chỉ lượt đầy đủ đi vào thống kê. Kết quả này hoàn tất việc nạp lại của ngày 13 và không thay thế kiểm chứng tuần 3 ngày 18.

### Tái lập khi cần

1. Import [tv4_week2_reload.ipynb](../eval/notebooks/tv4_week2_reload.ipynb), chọn GPU T4 và bật Internet để cài thư viện.
2. Dùng **Add Input** cho Dataset riêng tư tạo từ `dist/vi-typo-calib-tv4-reload.zip` và **Output gốc của notebook TV3**. Cần ít nhất `mixed_sensitive.seed-17/run_meta.json` cùng toàn bộ `checkpoint/` của nó. Nên gắn đủ chín bản để kiểm tra tất cả tệp. ZIP báo cáo không chứa trọng số.
3. Chọn **Run All**. Notebook so khớp tệp, nạp S17 từ đĩa, chấm 56 câu đầu `clean/dev` theo ID với batch 8. Ngưỡng đạt là 0 lần đổi đáp án và sai lệch tuyệt đối lớn nhất của 224 log-xác suất không quá 0,01.
4. Tải `tv4_reload.zip` trong Output. Lệnh sau kiểm tra lại kết quả rồi cập nhật biên bản trên CPU. Nếu sai khác vượt ngưỡng, giữ kết quả để điều tra. Không hạ ngưỡng hay thay mẫu.

```powershell
python -X utf8 eval/scripts/reload_tv4.py --import-zip "$HOME/Downloads/tv4_reload.zip"
```

## Tái lập phần CPU

Có thể chạy trực tiếp các lệnh dưới từ thư mục gốc với dữ liệu trong `eval/results/current/`. Lệnh cuối tạo lại Dataset cho bước kiểm chứng.

```powershell
python -X utf8 eval/src/week2_quality.py --stage full --strict-exit
python -X utf8 eval/src/stats_bootstrap.py --split dev --qa-md eval/qa/week2_dev_bootstrap.md
python -X utf8 eval/src/plot_results.py --tv1-score-run eval/results/current/tv1_score_run.json --tv3-progress eval/results/current/progress_manifest.json
python -X utf8 eval/scripts/build_tv4_bundle.py --reload
```

Để nhập lại từ ZIP gốc cần `outputs/week1/` có tokenizer tuần 1 và thư mục `week2_inputs/` đã tạo bởi [bộ đóng gói TV3](../scripts/build_tv3_week2.py). Sau đó chạy `python -X utf8 eval/scripts/review_tv3.py "$HOME/Downloads/tv3_week2_reports.zip"` trước các lệnh trên. Bộ kiểm thử dùng `python -X utf8 -m unittest discover -s tests`.

[Notebook đầy đủ](../eval/notebooks/tv4_week2_kaggle.ipynb) và [bộ chấm theo lô](../eval/scripts/eval_week2_batch.py) dành cho việc tái lập toàn bộ. Không cần chạy thêm GPU để hoàn thành tuần 2 của TV4.
