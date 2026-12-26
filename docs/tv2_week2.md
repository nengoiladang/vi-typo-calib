# TV2 · Dữ liệu tuần 2

Bản đối chiếu dùng dữ liệu `frozen_candidate` ngày 15/12 và [kế hoạch ngày 27/12](../PLAN.md). Test vẫn khóa. Các kết quả dev dưới đây cần tính lại nếu danh sách giữ hoặc loại thay đổi sau phân xử.

## Kiểm duyệt và phạm vi dữ liệu

Ngày 27/12, TV2 đã rà và xác nhận đủ [100 cặp](../data/tv2/review_tv2.csv), gồm 17 cặp dev và 83 cặp test. TV2 giữ 87 biến thể, đề nghị loại 12 và sửa 1. Mẫu test chỉ dùng để kiểm nghĩa.

[Phiếu TV1](../data/tv2/review_tv1.csv) do Codex AI đánh giá. Nhóm trưởng đồng ý dùng phiếu TV2 có gợi ý từ Codex AI. TV2 giữ nguyên quyết định và lý do được gợi ý cho cả 100 cặp. Vì hai lượt có chung nguồn hỗ trợ, tỷ lệ trùng dưới đây chỉ mô tả hai phiếu trước phân xử và không đo mức đồng thuận giữa hai người đọc độc lập.

| Loại lỗi | Trùng quyết định | Tỷ lệ trùng | Bất đồng |
| --- | ---: | ---: | ---: |
| Bỏ dấu | 44/50 | 88% | 6 |
| Đảo ký tự | 46/50 | 92% | 4 |
| Tổng | 90/100 | 90% | 10 |

Chạy `python scripts/tv1_week2.py --reviews-only` để tạo `outputs/week2/tv1/review.json`. Mục `disagreements` liệt kê 10 cặp cần TV1 và TV2 xem lại, gồm cả đề nghị sửa. Cả 100 cặp còn chờ ghi kết luận chung vào cột `adjudication` trên hai phiếu theo [quy trình phân xử](week1_review.md). Bản tạm vẫn dùng danh sách loại ngày 15/12.

Sau khi chốt, chạy `python scripts/freeze_week1.py`, dựng lại Parquet bằng `python eval/src/data_belebele.py` và tạo lại các bảng tuần 2. Nếu sửa nội dung biến thể, cần lập phiên bản mới và duyệt lại cặp đó trước khi khóa.

| Phạm vi | Chuẩn | Bỏ dấu | Đảo ký tự | Đủ ba điều kiện |
| --- | ---: | ---: | ---: | ---: |
| Dev | 179 | 179 | 177 | 177 |
| Test, chỉ kiểm danh sách ID | 718 | 717 | 710 | 709 |

Không có đoạn đọc chung giữa dev và test. Có 10 câu thiếu vị trí đảo hợp lệ. [Nhật ký tạm](../data/tv2/adjudication.json) loại thêm 3 câu gốc và 1 biến thể riêng. Các bảng dùng [manifest theo từng điều kiện](../data/tv2/active_manifest.jsonl). Mã kiểm tra phiên bản, Parquet, danh sách ID và các file bàn giao nằm trong [audit.json](../data/tv2/week2/audit.json).

## CT01 · Mật độ lỗi

Đếm số đơn vị đã sửa trên tổng số vị trí đủ điều kiện trước khi lọc. Với câu ngắn, nếu có vị trí hợp lệ thì ít nhất một vị trí được sửa. Vì vậy tỷ lệ đảo ký tự trên câu hỏi cao hơn mức đặt 5%.

| Nguồn | Bỏ dấu | Đảo ký tự |
| --- | ---: | ---: |
| 1.000 đoạn Wikipedia, chỉ phần đầu | 16.556/164.965 (10,04%) | 4.029/79.897 (5,04%) |
| 180 câu dev gốc | 228/2.207 (10,33%) | 178/1.022 (17,42%) |
| 720 câu test gốc, chỉ đếm metadata | 968/9.102 (10,64%) | 712/4.141 (17,19%) |

Nguồn [Wikipedia tiếng Việt](https://huggingface.co/datasets/wikimedia/wikipedia/tree/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.vi) dùng CC BY-SA 3.0 và [Belebele vie_Latn](https://huggingface.co/datasets/facebook/belebele/blob/c8e56b6fb6e58e7000e648ffb8828375ac7c059b/data/vie_Latn.jsonl) dùng CC BY-SA 4.0. Giữ đường dẫn từng bài ở `source` và từng đoạn đọc ở `link`. Xem [quy tắc chuẩn hóa, lọc trùng và cấp phép](tv2_week1.md).

## CT02 · Câu hỏi bổ sung

[5 nhóm TV2](../data/tv2/behavioral.jsonl) kiểm tra vai trò người tham gia, mốc giờ, quan hệ giữa đồ vật và thuộc tính, lịch hoạt động và thứ hạng. Đối chiếu đáp án theo đoạn đọc cho 5 nhóm TV1 và 5 nhóm TV2. Ba bản chuẩn, bỏ dấu và đảo ký tự dùng chung nhãn. Câu đổi nghĩa có nhãn khác.

| Nhóm | Chuẩn và hai bản lỗi | Đổi nghĩa |
| --- | --- | --- |
| tv1-01 | A · bến Bắc | C · bến Tây |
| tv1-02 | B · tổ Hai | D · tổ Một |
| tv1-03 | C · phòng 3 | B · phòng 4 |
| tv1-04 | D · nhà thi đấu | B · sân cỏ |
| tv1-05 | A · Lan | D · Hoa |
| tv2-01 | C · bác tài nhặt khăn | B · nhân viên trực bến trả khăn |
| tv2-02 | B · 10 giờ | D · 11 giờ |
| tv2-03 | D · bình vàng | A · bình trắng |
| tv2-04 | A · thứ tư | D · thứ năm |
| tv2-05 | C · đội Xanh | B · đội Tím |

[Bảng ghép hiện có](../data/tv2/week2/behavioral_inputs.jsonl) gồm 40 đầu vào, A/B/C/D mỗi nhãn 10 lần. Chờ mỗi thành viên TV3, TV4 đưa 5 nhóm theo cùng cấu trúc vào `data/tv3/behavioral.jsonl` và `data/tv4/behavioral.jsonl`. Dùng ID riêng có tiền tố thành viên và tạo lỗi với seed 17. Khi đủ 20 nhóm, script cân bằng vị trí nhãn nếu cần, giữ chung thứ tự lựa chọn trong mỗi nhóm. Rà nội dung và đáp án một lần nữa trên bản xuất 80 dòng trước khi chốt. Dùng các trường đoạn đọc, câu hỏi và lựa chọn cho prompt. Tính INV và DIR riêng, tách khỏi phép so sánh chính.

## CT03 · TIR của câu hỏi dev

[Bảng 356 cặp](../data/tv2/week2/dev_tir.csv) dùng `item_id`, `passage_id` và `condition` của TV4. Mã hóa riêng câu hỏi bằng tokenizer Qwen đã chốt, bỏ token đặc biệt. TIR bằng chênh lệch số token chia cho số token câu gốc. Trên từng cặp, lấy biên nhãn đúng của câu chuẩn trừ biên của câu lỗi. Biên là điểm log của nhãn đúng trừ điểm lớn nhất của ba nhãn còn lại.

| Lỗi | Cặp | TIR TB | TIR trung vị | Giảm biên TB | Spearman | Đổi đáp án |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bỏ dấu | 179 | 2,333% | 0% | 0,4034 | −0,00167 | 12 |
| Đảo ký tự | 177 | 9,399% | 8,333% | 0,2999 | 0,03390 | 13 |

Có 104 cặp bỏ dấu và 101 cặp đảo ký tự bị giảm biên dù đáp án dự đoán giữ nguyên. Hai hệ số gần 0 cho thấy liên hệ theo hạng yếu trên dev. Dùng các dự đoán FP16 tuần 1 đã lưu, ghép lại theo ID còn hiệu lực sau lọc. Kiểm tra mã câu hỏi, mã đoạn, nhãn, prompt và SHA-256 từng tệp trước khi tính. Đây là phân tích thăm dò trên dev.

## Đối chiếu đầu vào AWQ

[9 mã tham chiếu](../data/tv2/week2_manifest_refs.json) lấy từ mục `manifest_dry_run` trong đầu ra Kaggle của [notebook tuần 1](../notebooks/week1_acceptance_kaggle.ipynb). Cả 9 tiền tố SHA-256 khớp [bảng TV1](tv1_week2.md). Thứ tự cột `counts` là chuẩn, bỏ dấu, đảo ký tự.

Đã mã hóa lại 3.000 chuỗi từ kho, tái tạo phần chọn ngẫu nhiên C và R bằng bộ chọn TV1. Số chuỗi và số ID riêng khớp bảng TV1. Mỗi C có 65.536 token chuẩn. Mỗi R có 32.768 / 16.384 / 16.384 token. Phần chuẩn của S dùng chung với R theo từng seed.

| Seed | C · chuỗi / ID | R · chuỗi / ID | S · số chuỗi chuẩn theo TV1 |
| --- | ---: | ---: | ---: |
| 17 | 160 / 160 | 159 / 152 | 79 |
| 42 | 158 / 158 | 159 / 153 | 80 |
| 2026 | 159 / 159 | 160 / 146 | 81 |

Repo thiếu bảng điểm FP16 toàn kho, nội dung 9 manifest chính và log chạy AWQ chính. Do đó phần chọn theo điểm nhạy, thứ tự token thực nạp và số liệu từng lần chạy vẫn chờ đối chiếu. `verified_manifests` để trống đến khi có gói gốc. `input_digest` chỉ băm ID, biến thể và dãy token đã tái tạo.

## Chạy lại

Từ gốc repo, dùng môi trường CPU của nhóm. Lần đầu script tải riêng tokenizer nếu chưa có trong `.cache/raw`. Kết quả mặc định ở `outputs/week2/tv2`.

```powershell
python -X utf8 scripts/tv2_week2.py
python -X utf8 -m unittest discover -s tests -p test_tv2_week2.py -v
```

Khi có gói TV1 đã giải nén chứa `scoring/full` và `selections`, thêm `--handoff outputs/week2/tv1`. Khi có log TV3 theo thư mục từng bản, thêm tiếp `--awq-runs outputs/week2/quant`. Script dựng lại manifest, đối chiếu token qua bộ nạp của TV3 và ghi mã lượt có log hoàn tất, nạp lại thành công. Thiếu log thì `run_id` là `null`. Để cập nhật bản bàn giao sau khi duyệt, thêm `--output data/tv2/week2` và kiểm tra thay đổi trước khi commit.
