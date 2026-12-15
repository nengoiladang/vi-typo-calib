# Dữ liệu tuần 1

Các file dùng chung nằm trong [data/tv2](../data/tv2). TV1 chạy thử với `pilot20.jsonl` trước. Đây là 20 dòng đầu của `candidates.jsonl`, giữ nguyên ID để đối chiếu khi chạy cả kho.

## Kho hiệu chuẩn

Lấy mẫu có seed từ 10.000 bài đầu của shard 0 trong [Wikipedia tiếng Việt, bản 20231101](https://huggingface.co/datasets/wikimedia/wikipedia/tree/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.vi). Mỗi bài lấy một đoạn đầu, chuẩn hóa Unicode NFC và khoảng trắng. Trường `source` dẫn về bài gốc và lịch sử đóng góp của các tác giả Wikipedia. Các đoạn trích và bản tạo lỗi dùng [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).

Đối chiếu đoạn sạch với 488 đoạn Belebele và các đoạn đã lấy. Sau khi chuyển về chữ thường và tách từ, kiểm tra trùng khớp rồi so các cụm 5 từ liên tiếp. Loại nếu số cụm chung chiếm ít nhất 50% số cụm phân biệt của bên ngắn hơn. Ngưỡng này dùng để lọc trùng văn bản, có thể bỏ sót câu diễn đạt lại.

Trong 1.223 bài đã xét, 221 bài quá ngắn (dưới 240 token ở cửa sổ đầu) và 2 bài gần trùng với bài Wikipedia khác. Xem `dedup.jsonl` để tra ID, bài đối chiếu và tỷ lệ trùng. 1.000 đoạn còn lại thuộc cùng nhóm nguồn `viwiki`. Cách lấy mẫu này chỉ bao phủ một phần của bản dump.

Tách phần tiếp nối trước khi tạo lỗi. TV1 dùng 64 token đầu của phần này cho cả ba bản. Sau khi ghép bằng tokenizer Qwen2.5-1.5B-Instruct, độ dài từ 231 đến 457 token.

## Belebele

Chia nội bộ [Belebele vie_Latn](https://huggingface.co/datasets/facebook/belebele/blob/c8e56b6fb6e58e7000e648ffb8828375ac7c059b/data/vie_Latn.jsonl) theo đoạn đọc trước khi tạo lỗi. Bản gốc và biến thể dùng [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Mỗi dòng giữ nguyên các trường gốc, bao gồm link, đoạn đọc, câu hỏi, bốn lựa chọn và đáp án.

| Tập | Đoạn đọc | Câu gốc | Bỏ dấu | Đảo ký tự |
| --- | ---: | ---: | ---: | ---: |
| dev | 98 | 180 | 180 | 178 |
| test | 390 | 720 | 720 | 712 |

Bảng trên là dữ liệu nguồn. TV4 ghép theo `question_id`, nhóm theo `document_id`. Đọc câu chuẩn từ `question` và hai bản lỗi từ `noisy_questions`. Có 10 câu thiếu từ đủ điều kiện để đảo ký tự, ví dụ “Xavier Zayat là ai?”. Xem `missing_pairs.json` trước khi ghép. Sau rà soát, dùng `active_manifest.jsonl` cho mọi mô hình. Khi so sánh đủ ba điều kiện, sử dụng cùng giao ID. [Bản khóa tạm](week1_review.md) có 177 ID chung trên dev và 709 trên test.

## Tạo lỗi và rà nghĩa

Dùng seed 17 kết hợp với ID và loại lỗi để cố định từng biến thể. Các seed 17, 42, 2026 của TV1 chỉ thay đổi cách chọn mẫu. Bỏ qua số, từ có chữ hoa và các cụm tên đã đánh dấu. Tách từ theo chuỗi ký tự chữ, bỏ dấu ở khoảng 10% từ có dấu (kể cả đ → d), hoặc đảo hai ký tự kề nhau khác nhau ở khoảng 5% từ dài ít nhất 4 ký tự. Làm tròn gần nhất, tối thiểu một từ nếu có thể. Vì vậy tỷ lệ trên câu ngắn có thể cao hơn mức đặt. `noise_metadata` lưu số từ, tỷ lệ thực tế, vị trí và nội dung từng lần sửa.

TV1 và TV2 điền riêng `review_tv1.csv` và `review_tv2.csv` cho cùng 100 cặp, mỗi loại 50 cặp. Đọc cả đoạn gốc nếu cần. Kiểm tra câu hỏi còn cùng ý, cùng đáp án và có bị nhầm tên, số hoặc phủ định hay không. Ghi `decision` (keep, revise, exclude), `reason` và `reviewed_at`. Sau khi cả hai đọc xong, đối chiếu theo `pair_id`, giải quyết bất đồng rồi ghi `adjudication`. Lưu lý do và số cặp bị loại trước khi xem dự đoán test.

Codex AI đã điền nhận xét vào phiếu đầu. [Quy trình chốt dữ liệu](week1_review.md) mô tả lượt đọc độc lập còn lại và cách khóa phiên bản. Nếu sửa quy tắc, tạo bản mới và rà lại những cặp bị ảnh hưởng.

## Chạy lại

Từ thư mục gốc của repo, dùng Python 3.13 và một thư mục đầu ra mới. Lần đầu cần tải khoảng 300 MB. Ba file nguồn được kiểm tra SHA-256 và lưu tại `.cache/raw`.

```powershell
python -m pip install -r requirements-kaggle.txt
python -m vi_typo_calib.week1 --seed 17 --output outputs/week1
python -m vi_typo_calib validate --input outputs/week1/candidates.jsonl --exclude-documents outputs/week1/exclude_documents.json
```

Lệnh tạo dữ liệu gốc sinh hai phiếu trống. Đối chiếu 10 hash nguồn trong `version.json` với bản bàn giao. Bản khóa tạm bổ sung hash của hai phiếu, nhật ký xử lý và manifest sau lọc.
