# Hợp đồng dữ liệu TV2 → TV1 → TV3

## Đầu vào JSONL, UTF-8

Mỗi dòng là một đoạn ứng viên. Xem cấu trúc hoàn chỉnh trong `examples/candidates20.jsonl`; file đó là **dữ liệu tự soạn để thử mã**, không phải dữ liệu nghiên cứu.

| Trường | Kiểu / yêu cầu |
| --- | --- |
| `id` | Chuỗi không rỗng, duy nhất, ổn định khi đổi thứ tự file |
| `document_id` | ID tài liệu gốc dùng chia dữ liệu và loại trùng |
| `source` | Nguồn có thể truy lại; dữ liệu thật nên lưu URL, revision, giấy phép và ngày thu thập trong trường bổ sung |
| `stratum` | Nhóm nguồn hoặc chủ đề, được chốt trước chọn mẫu; không thay theo điểm |
| `split` | Bắt buộc `calibration`; chương trình từ chối `dev`/`test` |
| `synthetic` | Boolean bắt buộc; dữ liệu thật là `false`, fixture là `true` |
| `clean_prefix` | Phần đầu sạch, đã chuẩn hóa trước khi tạo lỗi |
| `continuation` | Cùng phần tiếp nối sạch cho cả ba điều kiện; tối thiểu 64 token theo tokenizer Qwen đã chốt |
| `noisy_prefixes.strip_diacritics` | Chỉ thay đổi prefix; bỏ dấu khoảng 10% từ có dấu theo quy tắc TV2 |
| `noisy_prefixes.swap_adjacent` | Chỉ thay đổi prefix; đảo hai ký tự kề khác nhau ở khoảng 5% từ dài ít nhất 4 ký tự |
| `noise_metadata` | Nên có seed, tỷ lệ yêu cầu/thực tế, số từ đủ điều kiện/đã đổi, vị trí đổi, phiên bản bộ tạo lỗi và vùng bảo vệ |

Hai loại lỗi phải tạo ra prefix khác với bản sạch cả ở mức chuỗi lẫn token. Đoạn quá ngắn dẫn đến không tạo được lỗi cần được TV2 xử lý hoặc loại có ghi lý do. TV1 không tạo lại nhiễu theo seed chọn mẫu: **các biến thể cố định**, chỉ thay seed chọn mẫu 17/42/2026.

TV2 tách `x/t` trước khi tạo lỗi. Giữ khoảng trắng đầu continuation như văn bản gốc; không `.strip()` riêng hai phần. TV1 tokenize `t` riêng, giữ 64 ID đầu, tokenize ba prefix riêng rồi ghép. Nếu có văn bản dư sau 64 token, chỉ phần 64 token được dùng. Với đoạn quá dài, TV2 chọn lại cùng cửa sổ sạch, tạo lại cả hai lỗi và đổi phiên bản kho. Không đưa test hay phần tiếp nối của test vào kho hiệu chuẩn.

## Kiểm tra không rò rỉ và giữ ý nghĩa

Lệnh `validate` kiểm tra schema, ID trùng và trùng **chính xác** của `clean_prefix + continuation`. Thêm `--exclude-documents path.json` với một JSON array các ID tài liệu đánh giá để kiểm tra giao ID. Không có file này thì không có kiểm tra giao tập theo ID; dù có file vẫn chưa chứng minh không trùng gần, không dịch lại hoặc không sao chép giữa các nguồn. TV2 phải bàn giao manifest chia theo tài liệu, hash phiên bản và nhật ký loại trùng/gần trùng riêng.

Với dữ liệu đánh giá, chỉ làm lỗi trên câu hỏi; không đổi đoạn văn, lựa chọn và nhãn. TV1/TV2 đọc độc lập ít nhất 100 câu hỏi biến thể (50 mỗi loại). Trước khi có dự đoán test, ghi mỗi lượt đọc với các trường:

`pair_id, question_id, document_id, noise_type, clean_question, noisy_question, reviewer, decision, reason, reviewed_at, adjudication`.

`decision` nhận `keep`, `revise`, `exclude`; `adjudication` ghi quyết định chung sau khi giải quyết bất đồng. Loại/sửa các trường hợp mơ hồ, thay đổi ý hoặc đụng số/tên riêng được bảo vệ. Áp dụng quyết định chung cho mọi mô hình. Chưa có dữ liệu nên chưa có lượt đọc độc lập nào được ghi; fixture không thay thế bước này.

## Đầu ra chấm điểm

Thư mục `score` chứa:

- `scores.csv`: một dòng/ID, nguồn, stratum, cờ synthetic, hash target, ba loss và hai điểm nhạy.
- `scores.jsonl`: các cột trên và token IDs, độ dài prefix, checksum từng dòng để chọn mẫu không phải tokenize lại.
- `run.json`: trạng thái, model/tokenizer revision, cấu hình, hash đầu vào/mã/đầu ra, runtime, thời gian và bộ nhớ.

Chỉ thư mục có `status=complete`, đúng toàn bộ ID và checksum mới được phép chọn mẫu. Resume chỉ tái sử dụng dòng đã ghi xong khi đầu vào, cấu hình, model, mã chấm và runtime trùng khớp. Dòng JSON dở do hủy tiến trình cứng gây lỗi rõ ràng; cần giữ bản gốc, kiểm tra log rồi phục hồi bản checkpoint hợp lệ, không xóa dòng tùy tiện.

## Manifest chuyển TV3

Tên file: `<method>.seed-<seed>.json`. Mỗi entry có ID, nguồn, loại đầu vào, điểm, `token_ids`, `useful_tokens`, `prefix_tokens`, `original_tokens`, `continuation_tokens_kept`. Tổng `len(token_ids)` là 65.536 cho một lượt thật; mỗi chuỗi tối đa 512. Padding do backend AWQ thêm phải có attention bằng 0 và không được cộng vào token hữu ích.

TV3 dùng nguyên token IDs với cùng tokenizer revision. Có thể tạo tensor `input_ids` và attention toàn 1 cho chuỗi riêng, hoặc padding phải dùng attention mask đúng. Không chèn thêm chat template/BOS/EOS, không decode/tokenize lại, không đổi cách đóng gói trong lúc chạy các đối chứng. Thư viện AWQ nào tự cắt, gộp hoặc bỏ attention mask cần adapter được kiểm chứng trong phần việc TV3.

`manifest_sha256` là SHA-256 của JSON canonical (sort keys, UTF-8, separators `(',', ':')`, không có chính trường hash). `synthetic_run=true` phải bị loại khỏi các lượt lượng tử hóa chính. Hạn ngạch theo stratum, tỷ lệ và top-pool audit có sẵn trong mỗi manifest để TV1/TV3 kiểm tra chéo.
