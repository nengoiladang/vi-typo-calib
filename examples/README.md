# Chỉ dùng để kiểm tra kỹ thuật

`candidates20.jsonl` gồm 20 đoạn **tự soạn**, `source=original-synthetic-fixture`, `synthetic=true`. Tái tạo bằng `python scripts/make_smoke_fixture.py`.

Bộ tạo lỗi trong script chỉ phục vụ fixture. Nó không thay thế quy tắc tạo lỗi, provenance, bảo vệ thực thể hay đánh giá giữ ý nghĩa của TV2.

`smoke_results/scoring/scores.csv` là bảng điểm từ tokenizer ký tự và mô hình FP16 nhỏ **khởi tạo ngẫu nhiên**. Điểm không có ý nghĩa về năng lực đọc hiểu. `smoke_results/selections/` dùng ngân sách minh họa 2.048 token, không phải 65.536 token của lượt lượng tử hóa chính. Mọi manifest đều có `synthetic_run=true`.

Các fixture token trong bộ kiểm tra selector mô phỏng ngân sách 65.536 token để kiểm tra bất biến; chúng cũng không phải dữ liệu nghiên cứu. Chưa có bảng điểm Qwen pretrained hay accuracy benchmark trong dự án.
