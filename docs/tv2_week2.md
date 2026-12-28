# TV2 · Dữ liệu tuần 2

**Bản dữ liệu ngày 27/12/2026 đã khóa kỹ thuật (`frozen`). Test vẫn khóa.** Đã phân xử 100 cặp, đồng bộ manifest và Parquet, lọc lại dự đoán dev theo ID, tính lại TIR và kiểm tra cả 9 manifest AWQ. Xem [hướng dẫn TV3](tv3_week2.md).

## Kiểm duyệt và phạm vi dữ liệu

Ngày 27/12, TV2 đã rà và xác nhận đủ [100 cặp](../data/tv2/review_tv2.csv), gồm 17 cặp dev và 83 cặp test. TV2 giữ 87 biến thể, đề nghị loại 12 và sửa 1. Mẫu test chỉ dùng để kiểm nghĩa.

Hai phiếu dùng chung nguồn đánh giá. TV2 giữ nguyên các quyết định và lý do được đề xuất cho cả 100 cặp. Tỷ lệ trùng với [phiếu TV1](../data/tv2/review_tv1.csv) chỉ mô tả kết quả trước phân xử và không đo mức đồng thuận giữa hai người đọc độc lập.

| Loại lỗi | Trùng quyết định | Tỷ lệ trùng | Bất đồng |
| --- | ---: | ---: | ---: |
| Bỏ dấu | 44/50 | 88% | 6 |
| Đảo ký tự | 46/50 | 92% | 4 |
| Tổng | 90/100 | 90% | 10 |

[Nhật ký phân xử](../data/tv2/adjudication.json) ghi căn cứ giải quyết từng bất đồng. Đối chiếu đoạn đọc, câu gốc, biến thể và bốn lựa chọn trước khi xem bất kỳ dự đoán test nào. Với 90 cặp trùng, giữ quyết định ban đầu. Với 10 cặp bất đồng, loại thêm 9 câu gốc vì nhãn không đủ căn cứ hoặc có nhiều cách hiểu và loại riêng một biến thể sửa vào tên “Hiệp sĩ dòng Đền”. Giữ nguyên các trường nhận xét, quyết định, người đọc và ngày trên hai phiếu. Chỉ điền cột kết luận chung.

Tổng cộng 87 cặp giữ, 13 cặp loại trong mẫu. Còn một câu dev có nhãn mơ hồ từ đợt kiểm nhãn 20 câu, nằm ngoài mẫu. Không thay đổi văn bản, nhãn nguồn, seed hay quy tắc tạo lỗi. Đã chạy `scripts/freeze_week1.py`, kiểm tra lại dữ liệu và phiên bản. [Quyết định ngày 14](../eval/qa/day14_team_decision.md) chấp nhận kết quả phân xử ngày 27/12, hủy lượt đọc độc lập bổ sung và giữ nguyên bản dữ liệu này.

| Phạm vi | Chuẩn | Bỏ dấu | Đảo ký tự | Đủ ba điều kiện |
| --- | ---: | ---: | ---: | ---: |
| Dev | 177 | 177 | 175 | 175 |
| Test, chỉ kiểm danh sách ID | 711 | 709 | 703 | 701 |

Không có đoạn đọc chung giữa dev và test. Có 10 câu thiếu vị trí đảo hợp lệ. [Nhật ký](../data/tv2/adjudication.json) loại tổng cộng 12 câu gốc và 2 biến thể riêng. Có 98 đoạn dev và 389 đoạn test còn ít nhất một câu. Các bảng dùng [manifest theo từng điều kiện](../data/tv2/active_manifest.jsonl). Mã kiểm tra phiên bản, Parquet, danh sách ID và các file bàn giao nằm trong [audit.json](../data/tv2/week2/audit.json).

## CT01 · Mật độ lỗi

Đếm số đơn vị đã sửa trên tổng số vị trí đủ điều kiện trước khi lọc. Với câu ngắn, nếu có vị trí hợp lệ thì ít nhất một vị trí được sửa. Vì vậy tỷ lệ đảo ký tự trên câu hỏi cao hơn mức đặt 5%.

| Nguồn | Bỏ dấu | Đảo ký tự |
| --- | ---: | ---: |
| 1.000 đoạn Wikipedia, chỉ phần đầu | 16.556/164.965 (10,04%) | 4.029/79.897 (5,04%) |
| 180 câu dev gốc | 228/2.207 (10,33%) | 178/1.022 (17,42%) |
| 720 câu test gốc, chỉ đếm metadata | 968/9.102 (10,64%) | 712/4.141 (17,19%) |

Nguồn [Wikipedia tiếng Việt](https://huggingface.co/datasets/wikimedia/wikipedia/tree/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.vi) dùng CC BY-SA 3.0 và [Belebele vie_Latn](https://huggingface.co/datasets/facebook/belebele/blob/c8e56b6fb6e58e7000e648ffb8828375ac7c059b/data/vie_Latn.jsonl) dùng CC BY-SA 4.0. Giữ đường dẫn từng bài ở `source` và từng đoạn đọc ở `link`. Xem [quy tắc chuẩn hóa, lọc trùng và cấp phép](tv2_week1.md).

## CT02 · Câu hỏi bổ sung

[Bảng ghép](../data/tv2/week2/behavioral_inputs.jsonl) có 80 đầu vào từ 20 nhóm, mỗi thành viên đóng góp 5 nhóm. Nguồn gồm [TV1](../data/tv1/behavioral.jsonl), [TV2](../data/tv2/behavioral.jsonl), [TV3](../data/tv3/behavioral.jsonl) và [TV4](../data/tv4/behavioral.jsonl). Năm nhóm do TV4 bàn giao thay thế bản dự thảo cùng ID trên nhánh TV3.

Bảng dưới ghi nhãn **sau khi cân bằng thứ tự lựa chọn** bằng seed 17. Chữ cái có thể khác file nguồn, nội dung đáp án được giữ nguyên. Bốn phiên bản của mỗi nhóm dùng chung thứ tự lựa chọn. Ở từng điều kiện, mỗi nhãn A/B/C/D xuất hiện đúng 5 lần.

| Nhóm | Chuẩn và hai bản lỗi | Đổi nghĩa |
| --- | --- | --- |
| tv1-01 | D · Bến Bắc | B · Bến Tây |
| tv1-02 | A · Tổ Hai | D · Tổ Một |
| tv1-03 | C · Phòng 3 | D · Phòng 4 |
| tv1-04 | B · Trong nhà thi đấu | D · Trên sân cỏ |
| tv1-05 | B · Lan | A · Hoa |
| tv2-01 | A · Bác tài | C · Nhân viên trực bến |
| tv2-02 | B · 10 giờ | C · 11 giờ |
| tv2-03 | A · Bình vàng | B · Bình trắng |
| tv2-04 | C · Thứ tư | B · Thứ năm |
| tv2-05 | B · Đội Xanh | D · Đội Tím |
| tv3-01 | C · Cầu thang bộ | A · Thang nâng |
| tv3-02 | A · Thứ sáu | C · Thứ tư |
| tv3-03 | B · Ba luống | C · Bốn luống |
| tv3-04 | C · Sách | A · Máy đọc |
| tv3-05 | D · Bệnh viện | A · Bưu điện |
| tv4-01 | C · Quầy số 4 | D · Quầy số 1 |
| tv4-02 | D · Thứ ba | B · Thứ tư |
| tv4-03 | D · Lớp 6A | A · Lớp 6C |
| tv4-04 | D · Đậu | C · Cà chua |
| tv4-05 | A · Hội trường | B · Sân trường |

Hai lỗi được tái tạo bằng seed 17. Chỉ đưa đoạn văn, câu hỏi và lựa chọn vào prompt. [Biên bản ngày 14](../eval/qa/day14_team_decision.md) đã chốt chạy riêng INV/DIR trên F, C17, R17 và S17, ngoài G.

## CT03 · TIR của câu hỏi dev

[Bảng 352 cặp](../data/tv2/week2/dev_tir.csv) dùng `item_id`, `passage_id` và `condition` của TV4. Mã hóa riêng câu hỏi bằng tokenizer Qwen đã chốt, bỏ token đặc biệt. TIR bằng chênh lệch số token chia cho số token câu gốc. Trên từng cặp, lấy biên nhãn đúng của câu chuẩn trừ biên của câu lỗi. Biên là điểm log của nhãn đúng trừ điểm lớn nhất của ba nhãn còn lại.

| Lỗi | Cặp | TIR TB | TIR trung vị | Giảm biên TB | Spearman | Đổi đáp án |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bỏ dấu | 177 | 2,371% | 0% | 0,4103 | 0,00414 | 12 |
| Đảo ký tự | 175 | 9,384% | 8,333% | 0,2890 | 0,02300 | 13 |

Có 103 cặp bỏ dấu và 99 cặp đảo ký tự bị giảm biên dù đáp án dự đoán giữ nguyên. Hai hệ số gần 0 cho thấy liên hệ theo hạng yếu trên dev. Dùng các dự đoán FP16 tuần 1 đã lưu, ghép lại theo ID còn hiệu lực sau lọc. Kiểm tra mã câu hỏi, mã đoạn, nhãn, prompt và SHA-256 từng tệp trước khi tính. Đây là phân tích thăm dò trên dev.

## Đối chiếu đầu vào AWQ

[9 mã tham chiếu](../data/tv2/week2_manifest_refs.json) lấy từ mục `manifest_dry_run` trong [bản ghi Kaggle tuần 1](../notebooks/archive/week1_acceptance_kaggle_20261215.ipynb). Cả 9 tiền tố SHA-256 khớp [bảng TV1](tv1_week2.md). Thứ tự cột `counts` là chuẩn, bỏ dấu, đảo ký tự.

Đã mã hóa lại 3.000 chuỗi từ kho, tái tạo phần chọn ngẫu nhiên C và R bằng bộ chọn TV1. Số chuỗi và số ID riêng khớp bảng TV1. Mỗi C có 65.536 token chuẩn. Mỗi R có 32.768 / 16.384 / 16.384 token. Phần chuẩn của S dùng chung với R theo từng seed.

| Seed | C · chuỗi / ID | R · chuỗi / ID | S · số chuỗi chuẩn theo TV1 |
| --- | ---: | ---: | ---: |
| 17 | 160 / 160 | 159 / 152 | 79 |
| 42 | 158 / 158 | 159 / 153 | 80 |
| 2026 | 159 / 159 | 160 / 146 | 81 |

Đã dùng `outputs/week1/scoring/full` và `outputs/week1/selections` để tái tạo cả C/R/S. `verified_manifests` đã có 9 mục, bao gồm đối chiếu thứ tự từng dãy token và mặt nạ của bộ nạp. Chỉ có một bản thử tuần 1. Bản `audit.json` trước GPU giữ `run_id` trống. Đã kiểm tra lại đủ 9 mã lượt với [log thực tế](../eval/results/current/progress_manifest.json).

## Chạy lại

Từ gốc repo, dùng môi trường CPU của nhóm. Lần đầu script tải riêng tokenizer nếu chưa có trong `.cache/raw`. Kết quả mặc định ở `outputs/week2/tv2`.

```powershell
python -X utf8 scripts/tv2_week2.py --handoff outputs/week1
python -X utf8 -m unittest discover -s tests -p test_tv2_week2.py -v
```

Có thể thay `outputs/week1` bằng thư mục giải nén `dist/tv1_week2.zip` chứa `scoring/full` và `selections`. Khi có log TV3 theo thư mục từng bản, thêm tiếp `--awq-runs outputs/week2/quant`. Script dựng lại manifest, đối chiếu token qua bộ nạp của TV3 và ghi mã lượt có log hoàn tất, nạp lại thành công. Thiếu log thì `run_id` là `null`. Để cập nhật bản bàn giao sau khi duyệt, thêm `--output data/tv2/week2` và kiểm tra thay đổi trước khi commit.
