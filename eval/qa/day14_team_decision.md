# Quyết định ngày 14 · Giao thức đánh giá

**Ngày 28/12/2026, nhóm đã chốt phương pháp. Đã cho phép chấm test trong phiên Kaggle tuần 3.** Nhóm dùng kết quả phân xử ngày 27/12 và hủy lượt đọc độc lập bổ sung. Nhóm xác nhận đủ quota. TV3 điều phối GPU theo [phân công](../../PLAN.md#5-phân-công-và-bàn-giao).

[Bản cấu hình chung](../../configs/day14_protocol.json) ghi các lựa chọn đã chốt. [Biên bản kỹ thuật](day14_protocol_freeze.md) đạt 6/6 và [bản chi tiết](../results/diagnostics/day14_gate.json) lưu mã kiểm tra. Sáu mục này xác nhận tính toàn vẹn của dữ liệu và lượt chạy. Chúng không xác minh tính độc lập của người đọc.

## Chấp nhận kết quả kiểm nghĩa ngày 27/12

Ngày 28/12/2026, trước khi chấm test, nhóm thay đổi yêu cầu kiểm duyệt trong `day14-v2`. Nhóm giữ [hai phiếu đã đối chiếu](../../docs/tv2_week2.md), [nhật ký phân xử](../../data/tv2/adjudication.json) và toàn bộ ID của bản `frozen`. Cả 100 cặp đã có kết luận, không thu thêm phiếu và không phân xử lại.

- **Trước phân xử**, hai phiếu trùng 90/100 quyết định, gồm 44/50 cặp mất dấu và 46/50 cặp đảo ký tự. Hai phiếu dùng chung nguồn đánh giá. TV2 giữ nguyên toàn bộ đề xuất từ nguồn này. Tỷ lệ trùng chỉ mô tả hai phiếu, không đo đồng thuận giữa hai người đọc độc lập.
- **Sau khi phân xử 10 bất đồng**, kết quả cuối của mẫu là **87 cặp giữ, 13 cặp loại**. Câu dev bị loại khi kiểm tra 20 nhãn nằm ngoài mẫu. Giữ nguyên văn bản, nhãn, danh sách loại và mẫu số đã dùng cho 30 lượt dev.

## Giao thức đã chốt

| Nội dung | Quyết định |
|---|---|
| Dữ liệu | Giữ [bản TV2 ngày 27/12](../../data/tv2/version.json) và [ID hiện hành](../../data/tv2/active_manifest.jsonl). |
| Mô hình và tokenizer | Giữ `Qwen/Qwen2.5-1.5B-Instruct` tại `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`. Một F dùng chung và chín bản AWQ W4A16, C/R/S với các seed 17, 42, 2026. |
| Prompt và điểm | Giữ `belebele-vi-mc-v1`. Tính log-xác suất FP32, lấy điểm lớn nhất. Nếu hòa ưu tiên A → B → C → D. Loại lượt có điểm không hữu hạn hoặc prompt bị cắt. |
| Ghép cặp | Ghép câu chuẩn với từng lỗi trên ID hợp lệ của lỗi đó, dùng cùng tập ID cho mọi mô hình. So chéo hai lỗi trên giao ba điều kiện. |
| Giả thuyết | Giữ [H1a, H1b, H2, H3](../../configs/tv1_week2.json) và [lịch sử bổ sung sau dev](../../docs/tv1_week2.md). |
| Chỉ số chính | Chỉ dùng G, trung bình đều độ chính xác trên câu nhiễu của S trừ R qua hai lỗi và ba seed. |
| Chỉ số bổ sung | B_T = D_R − D_S theo lỗi, TIR của câu hỏi, biên nhãn đúng và CT08. CT08 đã đo trên dev. |
| Bootstrap | Ghép cặp theo `passage_id`, lấy mẫu có hoàn lại 5.000 lần, seed 2026. CI 95% lấy phân vị 2,5% và 97,5%. Giữ chung các câu, điều kiện, cấu hình và seed mỗi lần rút đoạn. |
| INV/DIR | Chốt chạy riêng trên F, C17, R17 và S17. [20 nhóm](../../data/tv2/week2/behavioral_inputs.jsonl) × 4 đầu vào × 4 mô hình = 320 dự đoán. Báo số nhóm đúng đồng thời cả hai câu trên từng cặp chuẩn–lỗi và chuẩn–đổi nghĩa. Không đưa vào G. |

Với bản hiện hành, mỗi mô hình có 711 câu chuẩn, 709 cặp mất dấu và 703 cặp đảo ký tự, 701 ID chung. Dự kiến 21.230 dự đoán chính, chưa tính INV/DIR. Lịch ngày 15–17 lần lượt là F cùng bộ seed 17, bộ 42 và bộ 2026. Giữ [Output TV3 đầy đủ](../../docs/tv3_week2.md) và kiểm chứng độc lập ngày 18.

## Điều kiện mở test

- [x] Đã chốt phương pháp, mô hình và phạm vi INV/DIR. Quota đủ theo xác nhận của nhóm.
- [x] Chấp nhận kết quả kiểm nghĩa, phiên bản dữ liệu và mẫu số ngày 27/12. Đã ghi giới hạn của hai phiếu.
- [x] Người yêu cầu xác nhận mở test và trực tiếp vận hành phiên đầu trên Kaggle. Ghi theo bí danh Git cục bộ `nengoiladang`, lúc 17 giờ 18 ngày 28/12/2026 (UTC+7). Đây là một người đảm nhiệm hai vai trò.

Áp dụng [quyết định tuần 3](../../configs/week3_test.json) trên bản giao thức ngày 14. Gói test dùng `active_split: test`, `allow_test_eval: true` và cờ `--allow_test`. Bản cấu hình dev và metadata TV2 tại thời điểm khóa được bảo toàn để tái lập các lượt trước. [Notebook TV3](../../notebooks/tv3_week3_test_kaggle.ipynb) đã chạy đến S2026. [Biên bản nghiệm thu](../../docs/tv3_week3.md) ghi lại cả lần chạy tiếp sau khi gián đoạn.
