# Quyết định trước khi chấm test · Tuần 3

**Rà soát ngày 28/12/2026 · TV4 đã hoàn thành phần kỹ thuật tuần 2.** Sẵn sàng chuẩn bị tuần 3. Chưa có xác nhận chung để chạy test. Giữ `active_split: dev` và `allow_test_eval: false`.

[Biên bản kỹ thuật 6/6](day14_protocol_freeze.md) và [kết quả chạy lại S17](../results/reload_check/import.json) là bằng chứng cho nhóm xét duyệt. Tệp này dành cho quyết định của nhóm, tách riêng để chạy lại kiểm thử không ghi đè phần xác nhận.

## Đối chiếu với mục 6 của PLAN

| Điều kiện | Kết quả rà soát | Cần xác nhận |
|---|---|---|
| Kiểm nghĩa, phân xử, tách đoạn | Hai phiếu đủ 100 cặp, 90 quyết định trùng, 10 bất đồng đã phân xử. Dữ liệu `frozen`, 0 đoạn trùng giữa dev và test. | Hai phiếu có chung nguồn hỗ trợ AI. Chưa đáp ứng nguyên văn yêu cầu đọc độc lập. |
| Checkpoint, nạp lại và dev | Chín lượt đúng manifest, mỗi lượt 65.536 token. Bảng SHA-256 khớp 81 tệp. TV4 nạp riêng S17 và tái lập đủ 224 điểm. | Đạt. Duy trì quyền truy cập Output TV3 đủ trọng số cho tuần 3. |
| Cấu hình và ID | [Phiên bản dữ liệu](../../data/tv2/version.json), [ID hiệu lực](../../data/tv2/active_manifest.jsonl), [chọn mẫu](../../configs/tv1_week1.json), [AWQ](../../quant/config/awq_w4a16.json) và [chín manifest](../../data/tv2/week2_manifest_refs.json) đã đối chiếu. | Chấp thuận dùng đúng phiên bản đã kiểm tra. |
| Chấm và phân tích | [Giả thuyết TV1](../../configs/tv1_week2.json), [cấu hình TV4](../config/eval.yaml) và [biên bản ngày 14](../results/diagnostics/day14_gate.json) đã ghi quy tắc tính điểm, mẫu số và bootstrap. | Chốt phạm vi bộ phụ và thông qua giao thức trước khi xem dự đoán test. |
| Tài nguyên và người chạy | [Dự toán từ chín lượt T4](../results/current/progress_manifest.json) là 3,104 giờ cho test và benchmark, tương ứng 3,88 giờ sau khi cộng 25% dự phòng. | Chưa có số giờ GPU thực tế còn lại và xác nhận người vận hành. |

### Xử lý hai phiếu

[TV2](../../docs/tv2_week2.md) ghi nhận trưởng nhóm đã đồng ý dùng phiếu có hỗ trợ AI. TV2 giữ nguyên toàn bộ 100 gợi ý từ Codex AI, cũng là nguồn đánh giá phiếu đầu. Tỷ lệ 90% mô tả mức trùng giữa hai phiếu. Không sử dụng nó làm bằng chứng về độ đồng thuận giữa hai người đọc độc lập.

Để giữ nguyên yêu cầu trong [PLAN](../../PLAN.md), cần có lượt đọc độc lập, không xem quyết định cũ và dự đoán của mô hình. Gói `dist/week1_review_tv2.zip` đã được đối chiếu với 100 ID và văn bản gốc. Các cột quyết định, lý do, ngày và phân xử đều trống. Người đọc lưu kết quả riêng, giữ nguyên phiếu đã khóa.

Nếu nhóm chọn giữ cách rà soát đã dùng, cần ghi rõ điều chỉnh phương pháp và giới hạn trước khi chấm test. Nếu kết luận mới làm thay đổi ID, phải khóa lại dữ liệu và kiểm tra lại các kết quả liên quan trước khi chạy.

### Phạm vi đề xuất cho nhóm duyệt

- Giữ F và chín bản AWQ. Lịch ngày 15, 16, 17 lần lượt gồm F cùng C17/R17/S17, bộ seed 42 và bộ seed 2026. Tổng dự kiến 21.230 dự đoán chính. Mất dấu ghép 709 cặp và đảo ký tự ghép 703 cặp trên mỗi mô hình. So chéo ba điều kiện trên 701 ID chung.
- Giữ chỉ số chính G, các đối chiếu và giả thuyết H1a–H3. [Lịch sử phương pháp](../../docs/tv1_week2.md) ghi các bổ sung sau khi xem dev. TV4 chốt seed 2026 cho 5.000 lần bootstrap theo đoạn, bổ sung vào phần còn để ngỏ trong bản TV1. Không đổi ngưỡng chọn mẫu, prompt, seed hiệu chuẩn hay loại seed theo kết quả dev.
- [Bộ phụ INV/DIR](../../data/tv2/week2/behavioral_inputs.jsonl) có 20 nhóm, 80 đầu vào, mỗi nhãn xuất hiện 20 lần. Đề xuất chạy riêng F, C17, R17, S17 nếu đủ giờ, tối đa 320 dự đoán ngoài G.
- Dành thêm giờ thiết lập, nạp mô hình, bộ phụ và kiểm chứng độc lập ngày 18. Kiểm chứng S17 tuần 2 chỉ dùng dev. CT08 đã hoàn thành.
- Sau khi nhóm duyệt mới mở quyền đánh giá test theo [PLAN](../../PLAN.md). Lần chạy đầu cần cả cấu hình cho phép và cờ `--allow_test`. Biên bản này không tự đổi cấu hình.

## Phần nhóm xác nhận

| Nội dung cần ghi | Xác nhận của nhóm |
|---|---|
| Bằng chứng đọc độc lập hoặc quyết định điều chỉnh phương pháp và lý do | Chờ nhóm |
| Phiên bản dữ liệu, mô hình, giả thuyết và quy tắc chấm được duyệt | Chờ nhóm |
| Có chạy bộ phụ INV/DIR hay không | Chờ nhóm |
| Quota GPU còn lại, thời điểm kiểm tra và người vận hành | Chờ nhóm |
| Quyết định cho phép chạy test, thành viên xác nhận và thời điểm | Chưa phê duyệt |
