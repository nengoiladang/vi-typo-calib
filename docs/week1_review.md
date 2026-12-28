# Rà soát và khóa dữ liệu tuần 1

Ngày 15/12/2026, trạng thái là **`frozen_candidate`**. [Phiếu thứ nhất](../data/tv2/review_tv1.csv) đã có 100 quyết định. [Phiếu thứ hai](../data/tv2/review_tv2.csv) còn trống ở thời điểm đó. Bản khóa tạm dùng để tái lập các phép đo dev. Xem [kết quả phân xử tuần 2](tv2_week2.md) cho phiên bản hiện hành. Cờ `allow_test_eval` vẫn tắt.

## Kết quả đọc 100 cặp

Mẫu có 100 ID câu khác nhau, gồm 17 câu dev và 83 câu test. Lượt đọc dùng câu gốc, biến thể, đoạn đọc, phương án và nhãn nguồn. Việc đọc các câu test chỉ giới hạn ở mẫu kiểm nghĩa theo kế hoạch. Không chấm mô hình trên test hay xem dự đoán test. Các quyết định về dữ liệu được ghi trước khi tính lại số liệu dev.

| Loại lỗi | Dev | Test | Giữ | Loại riêng biến thể | Loại vì câu gốc |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bỏ dấu | 12 | 38 | 49 | 1 | 0 |
| Đảo ký tự | 5 | 45 | 48 | 0 | 2 |
| Cộng | 17 | 83 | 97 | 1 | 2 |

Ví dụ dev được giữ gồm “biến đổi pha” thành “biến doi pha” và “tấn công Iwasaki” thành “tấn cnôg Iwasaki”. Trong cả hai trường hợp, đoạn đọc vẫn xác định rõ từ bị sửa, đối tượng được hỏi và đáp án. Ở một câu khác, động từ sau khi bỏ dấu vẫn là từ tiếng Việt hợp lệ nhưng biểu đạt thái độ khác. Chỉ bản bỏ dấu của câu này bị loại.

## Quyết định về nhãn

[Phiếu kiểm nhãn 20 câu dev](../eval/qa/label_check_20.csv) giữ nguyên 19 kết luận Đúng và 1 kết luận Sai. Bản kiểm tra tự động tái tạo mẫu với seed 42 từ 180 câu dev gốc, đối chiếu ID, đoạn đọc, câu hỏi, bốn lựa chọn và nhãn trước khi lọc.

Với câu `bele-e4963e8206d39259-2`, đề hỏi nhận định **không chính xác** về ngôn ngữ phụ trợ. Nhãn C lại mô tả đúng mục đích của ngôn ngữ này. Cả A và B đều gán cho nó tính tự nhiên hoặc hữu cơ, trái với định nghĩa trong đoạn đọc. Do có nhiều lựa chọn có thể trả lời, loại ID này khỏi cả ba điều kiện và giữ nhãn C trong nguồn.

Câu trên nằm ngoài mẫu 100 cặp. Trong mẫu, hai câu khác có vấn đề từ bản gốc. Một câu phủ định có nhãn trùng với thông tin được nêu rõ. Một câu về lịch trình có nhãn thiếu căn cứ và nhiều phương án phù hợp hơn. Tạm loại cả hai ID khỏi ba điều kiện cho mọi mô hình. Chưa có kết luận về chất lượng nhãn của các câu ngoài phạm vi rà soát.

[Nhật ký quyết định](../data/tv2/adjudication.json) ghi ID, căn cứ, nhãn gốc và phạm vi loại. Không sửa đoạn văn, các lựa chọn, nhãn nguồn, chia tập hoặc quy tắc tạo lỗi. Tái tạo đúng nội dung và thông tin sửa của cả 900 câu từ seed 17.

## Phạm vi chấm

| Tập | Đoạn đọc | Chuẩn | Bỏ dấu | Đảo ký tự | ID chung cả ba |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dev gốc | 98 | 180 | 180 | 178 | 178 |
| Dev sau lọc | 98 | 179 | 179 | 177 | 177 |
| Test gốc | 390 | 720 | 720 | 712 | 712 |
| Test sau lọc, vẫn khóa | 390 | 718 | 717 | 710 | 709 |

Có 10 trường hợp vốn thiếu phép đảo hợp lệ, gồm 2 dev và 8 test. [Danh sách thiếu](../data/tv2/missing_pairs.json) giữ nguyên. Việc rà soát loại thêm 3 câu trọn vẹn và 1 biến thể, tương ứng 10 lượt chấm trên mỗi mô hình nếu tính cả hai tập. Mỗi cấu hình và seed dùng cùng [danh sách ID và điều kiện](../data/tv2/active_manifest.jsonl). Tổng số câu còn lại là 897. Không có đoạn đọc chung giữa dev và test.

[Phiên bản](../data/tv2/version.json) lưu 10 hash nguồn, 2 phiếu, nhật ký, manifest sau lọc và hash nội dung phiếu kiểm nhãn. Các tệp chuẩn hóa [Parquet](../eval/data/belebele_vie.parquet), [CSV](../eval/data/belebele_vie.csv) và [thống kê](../eval/data/split_summary.json) chỉ chứa ID được phép. Trường câu hỏi biến thể rỗng nếu thiếu hoặc bị loại. Dữ liệu hiệu chuẩn, điểm nhạy, 9 manifest chọn mẫu và checkpoint thử không đổi.

## Tính lại dev từ lượt Kaggle đã lưu

Đã đối chiếu đầu vào của từng ID còn lại với [lượt Kaggle ngày 15/12](week1_kaggle_results.md). Các câu giữ lại có cùng đoạn văn, câu hỏi theo điều kiện, bốn lựa chọn, nhãn, mã đoạn và cấu hình prompt. Sáu bảng lọc có 1.070 dòng dự đoán. Cả bộ gốc và bộ sau lọc đều đạt 156/156 kiểm tra. Không chạy suy luận mới. Hai mẫu 20 và 50 câu đầu dùng cho benchmark và kiểm tra batch giữ nguyên ID.

| Điều kiện | FP16 | AWQ thử, seed 17 | AWQ trừ FP16 (điểm %) |
| --- | ---: | ---: | ---: |
| Chuẩn | 129/179 (72,07%) | 108/179 (60,34%) | −11,73 |
| Bỏ dấu | 124/179 (69,27%) | 109/179 (60,89%) | −8,38 |
| Đảo ký tự | 129/177 (72,88%) | 106/177 (59,89%) | −12,99 |

Trên 177 ID chung, số câu đúng lần lượt là 128, 123, 129 với FP16 và 107, 108, 106 với AWQ. Checkpoint thử chỉ dùng 16 chuỗi. Kết quả này dùng để nghiệm thu kỹ thuật. So sánh phương pháp chọn mẫu cần các lượt đủ ngân sách ở tuần sau.

## Tái kiểm tra bằng CPU

Chạy tại thư mục gốc với ZIP Kaggle đã giải nén ở `outputs/week1`. Chọn thư mục kết quả mới khi lặp lại bước lọc. Các bảng dẫn xuất giữ hash nguồn, không dùng để tiếp tục suy luận bằng `--resume`.

```powershell
python -X utf8 eval/src/tv2_integrity.py
python -X utf8 eval/src/data_belebele.py
python -X utf8 scripts/reviewed_dev.py --run-root outputs/week1 --output outputs/week1_reviewed_v2
python -X utf8 scripts/audit_week1.py --run-root outputs/week1 --output outputs/week1_audit.json
python -X utf8 -m unittest discover -s tests -v
```

## Kế hoạch đọc độc lập ban đầu (đã hủy theo [quyết định ngày 14](../eval/qa/day14_team_decision.md))

1. Chạy `python scripts/build_week1_review.py` để tạo `dist/week1_review_tv2.zip`. Gói chỉ gồm phiếu trống và tài liệu đọc ngoại tuyến. Người đọc thứ hai ghi quyết định, lý do và ngày cho từng cặp trước khi xem phiếu đầu.
2. Đối chiếu theo `pair_id`. Giữ nguyên hai quyết định ban đầu. Ghi cùng kết luận cuối `keep` hoặc `exclude` vào `adjudication` trên cả hai phiếu. Lưu lý do bất đồng theo ID trong `disagreement_reasons` và cập nhật danh sách loại, ngày chốt trong `adjudication.json`. Nếu cần sửa biến thể, tạo phiên bản mới và duyệt lại cặp bị ảnh hưởng.
3. Chạy `python scripts/freeze_week1.py` để kiểm tra và khóa chính thức. Lệnh từ chối phiếu thiếu, hai phiếu trùng người hoặc sao chép nguyên nhận xét, quyết định chưa phân xử và sai khác với nguồn. Sau đó chạy lại nhóm lệnh kiểm tra CPU bên trên rồi đóng gói bằng `python scripts/build_week1_bundle.py`. Nếu câu giữ lại thay đổi nội dung, cần chấm lại phần chịu ảnh hưởng trên Kaggle.
4. Giữ khóa test cho đến khi chốt giao thức ngày 14 theo kế hoạch.
