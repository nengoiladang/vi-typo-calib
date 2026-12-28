# TV4 tuần 3 · Đánh giá và phân tích kết quả

Trên dev, chọn mẫu theo độ nhạy (S) đạt độ chính xác cao hơn chọn ngẫu nhiên (R) trung bình **0,19 điểm phần trăm** trên câu có lỗi. Khoảng tin cậy 95% của G từ −1,94 đến +2,32 điểm phần trăm. S kém R ở seed 17 và 42, hơn R ở seed 2026. Kết quả dev chưa đủ để xác định phương pháp nào có lợi thế. **Test vẫn khóa.**

[Nội dung slide 8–11](tv4_slides_8_11.md) · [Dự đoán từng câu](../eval/results/current/per_item/) · [Bảng ghép cặp](../eval/results/stats/pairs__dev.csv) · [Thống kê và khoảng tin cậy](../eval/results/stats/bootstrap__dev.md) · [Notebook Kaggle](../eval/notebooks/tv4_week3_kaggle.ipynb)

## Đối chiếu kết quả dev

Tuần 3, TV4 phân tích lại 30 lượt dev từ [kết quả tuần 2](tv4_week2.md) trên CPU. Nhóm giữ nguyên bản dữ liệu ngày 27/12, bộ chấm `tv4-week1-v1` và [giao thức `day14-v2`](../eval/qa/day14_team_decision.md).

| Hạng mục | Kết quả đối chiếu |
|---|---|
| Dự đoán | 5.290 dự đoán trên 10 mô hình và 3 điều kiện, đạt 732 kiểm tra về dữ liệu và kết quả chấm. |
| Checkpoint | Chín mã lượt AWQ khớp [manifest của TV2](../data/tv2/week2_manifest_refs.json) và [nhật ký TV3](../eval/results/current/progress_manifest.json). |
| Ghép cặp | 3.520 cặp chuẩn–lỗi khớp bảng tuần 2. Cả 20 dòng thống kê chuyển đáp án khớp [bảng của TV2](../data/tv2/week3/transitions.csv). |
| So sánh S và R | TV4 tính lại chênh lệch từ số câu đúng trên từng tập ID và kiểm tra cả sáu tổ hợp lỗi và seed với [kết quả ghép cặp](../eval/results/stats/bootstrap__dev.json). |

## CT09 · Điểm đáp án và biên nhãn đúng

Nhóm dùng Qwen2.5-1.5B-Instruct ở độ chính xác FP16 làm tham chiếu F. Ba cách hiệu chuẩn AWQ 4-bit gồm chọn ngẫu nhiên văn bản chuẩn (C), chọn ngẫu nhiên từ hỗn hợp có lỗi (R) và chọn theo độ nhạy từ hỗn hợp có lỗi (S). Mỗi cách dùng ba seed 17, 42 và 2026. Mỗi checkpoint dùng 65.536 token hiệu chuẩn. F dùng chung cho mọi đối chiếu.

Với mỗi câu hỏi, mô hình nhận cùng đoạn văn và bốn lựa chọn. Nhóm thay đổi riêng câu hỏi, tính log-xác suất của A, B, C, D bằng FP32 ngay sau prompt và chọn nhãn có điểm cao nhất. Nếu hòa, nhãn đứng trước theo thứ tự A đến D được ưu tiên. Một lượt có prompt bị cắt hoặc điểm không hữu hạn phải được kiểm tra và chạy lại.

### H1a và H1b · Ảnh hưởng của lỗi gõ trên F

Biên nhãn đúng là hiệu giữa điểm nhãn đúng và điểm lớn nhất trong ba nhãn còn lại. Khi mất dấu, biên trung bình của F giảm 0,410 nat, với khoảng tin cậy 95% từ 0,199 đến 0,654. Khi đảo ký tự, mức giảm là 0,289 nat, với khoảng từ 0,015 đến 0,590. Biên có thể giảm ngay cả khi đáp án vẫn giữ nguyên.

Tương quan Spearman giữa mức tăng tương đối số token câu hỏi (TIR) và mức giảm biên lần lượt là 0,004 và 0,023. Cả hai khoảng tin cậy đều chứa 0. Trong 12 câu mất dấu khiến F đổi đáp án, có 6 câu giữ nguyên số token. Chỉ đếm số token chưa giải thích được các trường hợp này. [Phân tích ví dụ của TV2](tv2_week3.md) cung cấp văn cảnh cho từng thay đổi.

## CT10 · Độ chính xác và so sánh ghép cặp

| Mô hình | Câu chuẩn, 177 câu | Mất dấu, 177 câu | Đảo ký tự, 175 câu |
|---|---:|---:|---:|
| F | 71,75% | 68,93% | 72,57% |
| C | 64,41% | 64,03% | 63,05% |
| R | 64,03% | 63,28% | 64,57% |
| S | 64,97% | 63,84% | 64,38% |

C, R và S là trung bình của ba seed. Mỗi cột dùng toàn bộ câu hợp lệ của điều kiện tương ứng. Chẳng hạn, trên 175 cặp đảo ký tự, F trả lời đúng 126 câu chuẩn và 127 câu có lỗi. Sáu câu chuyển từ đúng sang sai, bảy câu chuyển từ sai sang đúng. Chênh lệch ròng một câu che khuất 13 lần thay đổi đáp án.

Với mỗi loại lỗi, TV4 tính mức giảm độ chính xác D bằng độ chính xác trên câu chuẩn trừ độ chính xác trên câu lỗi của cùng tập ID. Khi so trực tiếp hai lỗi, nhóm dùng 175 ID có đủ cả ba điều kiện.

[Biểu đồ độ chính xác theo điều kiện](../eval/results/figures/fig1_accuracy_by_condition__dev.png) · [Bảng chuyển đáp án](../data/tv2/week3/transitions.csv)

### H2 · Mức giảm độ chính xác sau lượng tử hóa

Chênh lệch mức giảm độ chính xác giữa C và F là −2,45 điểm phần trăm khi mất dấu và +2,10 điểm khi đảo ký tự. Cả hai khoảng tin cậy đều chứa 0. Khi diễn giải H2, cần tính đến khác biệt giữa tham chiếu FP16 và cách thực thi AWQ với các tham số dấu phẩy động bfloat16.

### H3 · Chọn mẫu theo độ nhạy so với chọn ngẫu nhiên

G là trung bình đều của sáu chênh lệch độ chính xác S trừ R trên câu có lỗi. Bảng dưới đây dùng đơn vị điểm phần trăm. Nhóm tính trung bình trước khi làm tròn.

| Seed | S trừ R khi mất dấu | S trừ R khi đảo ký tự | Trung bình hai lỗi |
|---|---:|---:|---:|
| 17 | −1,13 | −1,14 | −1,14 |
| 42 | −1,69 | −3,43 | −2,56 |
| 2026 | +4,52 | +4,00 | +4,26 |

Độ lệch chuẩn mẫu của G qua ba seed là 3,60 điểm phần trăm. Nhóm lấy mẫu lại theo đoạn văn 5.000 lần với seed 2026. Mỗi khi rút một đoạn, nhóm giữ tất cả câu và biến thể của đoạn đó cho mọi mô hình và seed, rồi tính lại mẫu số theo từng lỗi. Khoảng tin cậy phản ánh biến động do lấy mẫu đoạn văn với ba seed đã chạy.

Để kiểm tra mức giảm do nhiễu có thu hẹp hay không, TV4 tính $B_T = D_R^T - D_S^T$. Với mỗi seed, $B_T$ cũng bằng chênh lệch S trừ R trên câu lỗi trừ đi chênh lệch trên các câu chuẩn tương ứng. Khi mất dấu, S hơn R trung bình 0,56 điểm trên câu lỗi nhưng hơn 0,94 điểm trên câu chuẩn. Vì vậy $B_T$ là −0,38 điểm. Khi đảo ký tự, $B_T$ là −1,14 điểm. Cả hai khoảng tin cậy 95% đều chứa 0.

[Biểu đồ chênh lệch và khoảng tin cậy](../eval/results/figures/fig2_method_contrasts_ci95__dev.png) · [Đối chiếu theo seed của TV1](../eval/results/current/rs_dev.json)

## Bộ kiểm thử hành vi

TV4 đã triển khai [bộ chấm INV/DIR](../eval/src/behavioral.py) cho [20 nhóm câu của TV2](../data/tv2/week2/behavioral_inputs.jsonl). Mỗi nhóm gồm một câu chuẩn, hai câu có lỗi và một câu đổi nghĩa. INV yêu cầu mô hình trả lời đúng cả câu chuẩn và câu lỗi, tính riêng từng lỗi. DIR yêu cầu đúng cả câu chuẩn và câu đổi nghĩa theo nhãn mới.

TV4 đã chạy thử 80 đầu vào bằng mô hình giả lập trên CPU. Bộ kiểm thử loại cả trường hợp giữ nguyên đáp án sai lẫn trường hợp đổi sang một đáp án sai khác. Khi nhóm mở test, TV4 sẽ báo số nhóm đạt trên 20 nhóm cho từng phép đo của F, C17, R17 và S17. Toàn bộ 320 dự đoán phụ nằm ngoài G.

## Chi phí và giới hạn

Theo [nhật ký TV3](../eval/results/current/progress_manifest.json), tổng thời gian AWQ cho chín checkpoint là 6,09 giờ trên Tesla T4. Việc chấm dev cho chín bản AWQ mất thêm 37,23 phút. [Bước chấm độ nhạy](../eval/results/current/tv1_score_run.json) mất 344,31 giây và dùng chung cho các seed. Các số liệu này chưa cho biết độ trễ khi suy luận; phép đo FP16 ở tuần 1 (`eval/results/bench/bench__fp16.json`) dùng bộ 20 prompt trước phân xử (gồm một câu đã loại ngày 27/12), nên ở tuần 3 nhóm sẽ đo lại đồng bộ F, C17, R17 và S17 trên cùng 20 prompt dev đã khóa.

[Biểu đồ chi phí trên Tesla T4](../eval/results/figures/fig3_cost_and_resources__dev.png)

Hai phiếu kiểm nghĩa dùng chung nguồn đánh giá có hỗ trợ AI. Tỷ lệ trùng 90/100 quyết định trước phân xử không đo độ đồng thuận độc lập giữa hai người. Lỗi mô phỏng cũng có thể làm câu tiếng Việt trở nên nhập nhằng. Kết quả chỉ áp dụng trong phạm vi mô hình, tập đọc hiểu và hai cơ chế tạo lỗi đã khảo sát.

## Tái lập trên CPU

Từ thư mục gốc, dùng môi trường đánh giá tuần 2. Các lệnh sau đọc dự đoán dev đã lưu và không tải trọng số.

```powershell
python -X utf8 eval/scripts/tv4_week3.py check
python -X utf8 eval/scripts/tv4_week3.py dev
python -X utf8 eval/scripts/build_tv4_bundle.py --week3
python -X utf8 -m unittest discover -s tests -p "test_tv4*.py" -v
```

[Mã đánh giá](../eval/scripts/tv4_week3.py) ghi kết quả riêng vào `outputs/week3/tv4/dev/`. Tệp `stats/audit__dev.json` lưu số lượt và mã kiểm tra. Bảng `stats/rs_effects__dev.csv` lưu chênh lệch trên câu chuẩn, $G_T$ và $B_T$ theo seed dưới dạng tỷ lệ. Xem `stats/bootstrap__dev.md` và ba biểu đồ trong `figures/`.

## Bàn giao

TV4 đã chuẩn bị [quy trình chấm theo ba đợt](../eval/README.md#tv4-week3), kiểm tra kết quả trước khi nối thêm seed và chạy thử notebook ở chế độ dev trên máy cá nhân. Nhóm đã xác nhận quota, còn chờ ghi người vận hành phiên đầu, người xác nhận mở test và thời điểm vào [biên bản](../eval/qa/day14_team_decision.md).

Sau khi nhóm duyệt, TV3 điều phối GPU và đo tài nguyên. TV4 sẽ kiểm tra 21.230 dự đoán chính, bàn giao kết quả từng câu cho TV1 và gửi TV2 bảng ghép cặp cùng bảng thống kê bootstrap. TV4 sẽ nạp lại S17 trong phiên độc lập trên cả ba điều kiện trước khi chốt kết quả, biểu đồ và slide theo [PLAN](../PLAN.md).
