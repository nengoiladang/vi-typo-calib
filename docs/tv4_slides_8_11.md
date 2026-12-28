# TV4 tuần 3 · Nội dung slide 8–11 và lời trình bày

Bản chữ thử dùng [kết quả dev](tv4_week3.md). Nhóm chưa chấm test; bản trình chiếu `.pptx` sẽ dựng sau khi chốt kết quả test.

## Slide 8. Độ chính xác trên tập dev

**F trả lời đúng 127 trong 177 câu chuẩn.** Ba cách hiệu chuẩn AWQ đạt trung bình từ 64,03% đến 64,97% trên cùng tập câu.

[Dùng hình độ chính xác theo điều kiện](../eval/results/figures/fig1_accuracy_by_condition__dev.png).

**Lời trình bày.** “Mỗi chấm đen biểu diễn một seed. Để giải thích vì sao F trả lời đúng thêm một câu khi đảo ký tự, chúng tôi xem lại đúng 175 cặp. Có sáu câu từ đúng thành sai và bảy câu từ sai thành đúng.”

## Slide 9. Chênh lệch giữa S và R đổi chiều theo seed

**Trên dev, G đạt +0,19 điểm phần trăm. Khoảng tin cậy 95% trải từ −1,94 đến +2,32.**

[Dùng hình chênh lệch ghép cặp](../eval/results/figures/fig2_method_contrasts_ci95__dev.png).

**Lời trình bày.** “Hai seed đầu cho hiệu âm. Seed 2026 cho hiệu dương. Chúng tôi giữ cả ba seed và lấy trung bình đều hai loại lỗi. Đường ngang cắt mốc 0 nên dữ liệu dev chưa cho thấy chiều khác biệt rõ ràng. Cũng chưa có cơ sở kết luận hai phương pháp tương đương.”

## Slide 10. Chi phí chọn mẫu và hiệu chuẩn trên Tesla T4

**Chấm độ nhạy một lần mất 5,74 phút. Tổng thời gian hiệu chuẩn chín bản AWQ là 6,09 giờ.**

[Dùng hình thời gian và bộ nhớ tuần 2](../eval/results/figures/fig3_cost_and_resources__dev.png).

**Lời trình bày.** “Chi phí chấm điểm nhạy phát sinh một lần cho cả kho. Để đánh giá trải nghiệm khi suy luận, chúng tôi sẽ đo độ trễ đến token đầu, tốc độ sinh các token tiếp theo và dung lượng bộ nhớ trên cùng 20 prompt cho bốn mô hình.”

## Slide 11. Giới hạn của kết quả dev

**Mất dấu làm giảm biên nhãn đúng của F trên dev. Lợi thế của S so với R còn chưa rõ.**

**Lời trình bày.** “Số token không đổi vẫn có thể đi kèm thay đổi đáp án. Hai phiếu kiểm nghĩa có chung nguồn hỗ trợ và chúng tôi mới khảo sát một mô hình với ba seed. Chúng tôi sẽ dùng tập test đã khóa để đánh giá các giả thuyết theo giao thức đã chốt.”

## Khi có kết quả chính thức

Giữ phần dev làm nhật ký phương pháp. Dùng [quy trình tuần 3](../eval/README.md#tv4-week3) để dựng lại bảng và hình từ test. Chỉ kết luận H3 sau khi đủ ba seed và kiểm chứng một checkpoint độc lập. Diễn giải theo [mục 4.2 của PLAN](../PLAN.md), báo cả kết quả âm, chênh lệch câu chuẩn và B của từng lỗi. Đưa bảng INV/DIR, số nhóm đúng cả cặp trên 20 nhóm và chi phí suy luận vào phần riêng. Cập nhật đồng thời lời trình bày, nhãn tập dữ liệu và nguồn hình.
