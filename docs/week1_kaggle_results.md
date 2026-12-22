# Kết quả nghiệm thu trên Kaggle ngày 15/12/2026

**Vòng chạy kỹ thuật tuần 1 đã đạt.** Nhóm đã chấm kho ứng viên bằng Qwen FP16, tạo bộ chọn mẫu, lượng tử hóa AWQ, nạp lại checkpoint và chấm trên dev. Kiểm tra lại bằng CPU cho cùng kết quả với `acceptance.json` của Kaggle. Cả 7 mục bằng chứng đều có đủ file và 156/156 kiểm tra dự đoán dev đều đạt.

**Các số dưới đây thuộc lượt gốc trước khi lọc.** Khi xuất ZIP, hai phiếu đều trống và một nhãn dev đang bị đánh dấu sai. [Báo cáo duyệt dữ liệu và tính lại dev](week1_review.md) ghi quyết định xử lý, số liệu mới và trạng thái khóa tạm. ZIP không chứa dự đoán test.

## Độ chính xác trên dev

Mỗi hàng so sánh hai mô hình trên cùng ID câu hỏi. Chênh lệch tính bằng accuracy của AWQ trừ accuracy của FP16.

| Điều kiện | FP16 | AWQ thử, seed 17 | Chênh lệch (điểm %) | Từ đúng thành sai | Từ sai thành đúng |
| --- | ---: | ---: | ---: | ---: | ---: |
| Chuẩn | 129/180 (71,67%) | 108/180 (60,00%) | −11,67 | 29 | 8 |
| Bỏ dấu | 124/180 (68,89%) | 109/180 (60,56%) | −8,33 | 24 | 9 |
| Đảo ký tự | 129/178 (72,47%) | 106/178 (59,55%) | −12,92 | 33 | 10 |

Hai câu dev không có phép đảo ký tự hợp lệ. Khi so sánh cả ba điều kiện trên đúng 178 câu chung, số câu đúng lần lượt là 128, 123, 129 với FP16 và 107, 108, 106 với AWQ. Không có prompt bị cắt. Trên 50 câu kiểm tra, đổi batch 1 sang 8 hoặc đổi phía padding đều giữ nguyên nhãn dự đoán của cả hai mô hình.

AWQ thử giảm độ chính xác trên cả ba điều kiện. Chỉ có một checkpoint `mixed_sensitive` với 16 chuỗi và 6.525 token, tương đương khoảng 10% ngân sách chính. Chưa thể kết luận chọn theo độ nhạy tốt hay kém hơn chọn ngẫu nhiên. Phép so sánh đó cần hai cấu hình hỗn hợp cùng seed và cùng ngân sách 65.536 token.

## Kiểm tra từng phần

| Phần | Kết quả đối chiếu |
| --- | --- |
| TV1 | Pilot có 60/60 mask và loss của 20 đoạn khớp lượt toàn kho. Đủ điểm của 1.000 đoạn. Mã hóa lại 3.000 chuỗi với tokenizer của checkpoint cho đúng token ID, mỗi đoạn dùng chung 64 token đích. Chấm toàn kho mất 344,31 giây và chọn mẫu mất 0,60 giây. |
| TV2 | 10/10 hash nguồn khớp. Bảng Parquet trong ZIP khớp cả sáu metadata đánh giá và có cùng nội dung bảng với bản trong repo. Các cặp thiếu phép đảo được ghi rõ trong `missing_pairs.json`. |
| TV3 | Tái tạo đúng cả 9 manifest từ bảng điểm. Một checkpoint thử AWQ W4A16 dùng BF16, SDPA, nhóm 128, lượng tử hóa đối xứng và bỏ qua `lm_head`. Có đủ 196 bộ trọng số đóng gói cùng scale trên 28 lớp. 9/9 hash file trong metadata checkpoint khớp. Log ghi nhận reload thành công và logits hữu hạn. |
| TV4 | Đối chiếu 1.076 dòng dự đoán, đủ 6 lượt dev và 12 checksum JSONL/CSV. Toàn bộ 538 dòng FP16 mới trùng dữ liệu dự đoán cũ. Cả ba lượt AWQ trỏ đến đúng mã lượt lượng tử hóa thử. |

Với lỗi bỏ dấu, độ tăng loss trung bình là +0,03333 và 758/1.000 đoạn có điểm dương. Với lỗi đảo ký tự, các con số tương ứng là +0,00658 và 613/1.000. Mỗi loại lỗi có 250 ứng viên thuộc nhóm 25% cao nhất trong nhóm nguồn `viwiki`.

Mỗi manifest chính chứa 158–162 chuỗi và đúng 65.536 token. Hai hỗn hợp dùng chung phần chuẩn và phân bổ 32.768 / 16.384 / 16.384 token cho văn bản chuẩn, bỏ dấu và đảo ký tự. Checkpoint thử dùng 8 / 4 / 4 chuỗi từ `mixed_sensitive.seed-17.json`, tương ứng 3.298 / 1.710 / 1.517 token. Chín mục trong `manifest_dry_run` chỉ xác nhận đầu vào tuần 2. Nhóm chưa lượng tử hóa chín bản chính trong lượt này.

## Chi phí trên Tesla T4

24 bước có ghi thời gian đều thành công, tổng cộng khoảng 30 phút 35 giây. Riêng AWQ mất 247,19 giây, toàn bộ lượt tạo và kiểm tra checkpoint mất 283,00 giây. VRAM cấp phát đạt đỉnh 3.417,8 MiB khi lượng tử hóa và 4.644,4 MiB lúc nạp lại.

Benchmark dùng cùng 20 prompt, 3 prompt khởi động và 3 lượt đo. Bảng dưới lấy trung bình thời gian và tốc độ khi sinh cố định 64 token mỗi prompt.

| Chỉ số | FP16 | AWQ thử |
| --- | ---: | ---: |
| VRAM sau nạp (MiB) | 2.945,3 | 1.097,3 |
| VRAM đỉnh khi sinh (MiB) | 3.018,8 | 3.038,4 |
| Thời gian đến token đầu (ms) | 69,89 | 333,58 |
| Tốc độ sinh sau token đầu (token/giây) | 16,88 | 15,70 |

AWQ giảm khoảng 62,7% VRAM ngay sau nạp. Khi sinh, VRAM đỉnh gần bằng FP16 và thời gian đến token đầu cao gấp khoảng 4,77 lần. Các số đo này áp dụng cho cấu hình Transformers, compressed-tensors và T4 của lượt thử.

Notebook ước tính **13,17 giờ GPU cho toàn kế hoạch**, đã gồm 25% dự phòng. Ước tính ngoại suy thời gian lượng tử hóa theo số chuỗi và thời gian đánh giá theo số câu. Cần cập nhật bằng lần chạy đủ ngân sách ở seed 17 và đối chiếu quota thực tế của tài khoản.

## Các đầu việc còn mở tại thời điểm xuất ZIP

1. TV1 và TV2 đọc độc lập 100 cặp, mỗi loại lỗi 50 cặp. Ghi lý do, giải quyết bất đồng và áp dụng quyết định chung trước khi đóng băng phiên bản dữ liệu.
2. TV4 cùng nhóm phân xử câu dev `bele-e4963e8206d39259-2`. Câu hỏi yêu cầu tìm mô tả **không chính xác**, trong khi đáp án nguồn C phù hợp với định nghĩa trong đoạn văn. Phiếu đánh dấu “Sai” vẫn được giữ nguyên. Ghi lại cách xử lý nhất quán giữa các mô hình trước khi mở test.
3. Nếu nhóm chỉ sửa câu hỏi đánh giá, có thể dùng lại điểm và manifest hiệu chuẩn. Chạy lại phần đánh giá chịu ảnh hưởng hoặc tính lại trên tập ID đã chốt nếu chỉ loại cặp. Khi kho hiệu chuẩn hoặc quy tắc tạo nhiễu trên kho thay đổi, cần tạo lại điểm và manifest tương ứng.

## Truy vết và tái kiểm tra

Gói kết quả `week1_acceptance_outputs.zip` có SHA-256 `4d27a196bbc3a78d43e2ba6ceee6d4ba5e42a381b3634322b5e8d440c62c280d`. Đã kiểm tra CRC của 76 file. Dữ liệu và trọng số được giữ ngoài Git. Các lệnh sau đọc thư mục đã giải nén ở `outputs/week1/` bằng CPU.

```powershell
python -X utf8 scripts/audit_week1.py --run-root outputs/week1 --output outputs/week1_audit.json
python -X utf8 eval/src/qa_checks.py --dataset outputs/week1/eval/data/belebele_vie.parquet --results-dir outputs/week1/eval/per_item --split dev --out outputs/week1_verification/qa_dev.json
```

Hash Parquet cho lượt này là `44b3d889e4f52e058ceecbbe16a82d560013f680113cbfbdadb59533182cb486`. Giữ nguyên metadata lượt cũ trong `eval/results/`. Sử dụng đồng thời Parquet và các bảng dự đoán của lượt mới khi kiểm tra.

Gói mã Kaggle có hash bắt đầu bằng `b7c921b4`, khác gói local ngày 10/12 bắt đầu bằng `3a625112`. Hash mã chấm điểm, mã AWQ và thông tin thực thi của sáu lượt dev đều khớp. Không đủ căn cứ xác nhận hai ZIP mã nguồn giống hệt nhau. Khi tái kiểm tra, bộ chạy local ban đầu so hạn ngạch theo URL từng bài thay vì nhóm nguồn. Đã sửa để kiểm tra số token theo từng loại lỗi và `stratum`, đối chiếu với hạn ngạch ghi trong manifest. Sau sửa, báo cáo nghiệm thu local trùng với Kaggle và 57/57 kiểm tra CPU đều đạt. Không thay đổi điểm, manifest, nhãn hoặc checkpoint đã nhận.
