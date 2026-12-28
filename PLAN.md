# Ảnh hưởng của lỗi chính tả đến khả năng đọc hiểu tiếng Việt của mô hình ngôn ngữ lớn lượng tử hóa 4-bit

**Phương pháp đề xuất — Lựa chọn dữ liệu hiệu chuẩn theo độ nhạy với lỗi gõ**

Đồ án NLP · 4 thành viên · 3 tuần · Ngày 1–21

Khi câu hỏi tiếng Việt bị mất dấu hoặc đảo ký tự, liệu mô hình 4-bit có trả lời đúng nhiều hơn nếu ưu tiên hiệu chuẩn bằng những đoạn mà mô hình FP16 nhạy với lỗi? Nhóm kiểm chứng bằng cách so sánh **chọn theo độ nhạy (S)** với **chọn ngẫu nhiên (R)** trên cùng ngân sách, nguồn, tỷ lệ nhiễu và seed. Phân tích riêng mức thay đổi so với câu chuẩn để đánh giá khả năng chống chịu lỗi.

> **Cập nhật ngày 28/12/2026** · [TV3](docs/tv3_week2.md) đã chạy 9 checkpoint và CT08. [TV4](docs/tv4_week2.md) đã hoàn tất 30 lượt dev, ghép cặp, bootstrap và kiểm chứng S17. [Cổng ngày 14](eval/qa/day14_protocol_freeze.md) đạt 6/6 kiểm tra kỹ thuật. [Giao thức chung](eval/qa/day14_team_decision.md) đã chốt, gồm INV/DIR. Nhóm dùng [kết quả phân xử ngày 27/12](docs/tv2_week2.md). **[TV3 tuần 3](docs/tv3_week3.md) đã hoàn tất 30 lượt test, 320 dự đoán INV/DIR và benchmark 4 bản trên T4.** [TV4 đã kiểm chứng lại S17](eval/results/week3/summary.json) trên cả ba điều kiện test, khớp toàn bộ đáp án và điểm log-xác suất.

**Đã hoàn tất phần kỹ thuật ngày 20.** [Bảng kiểm cuối](eval/qa/week3_checks.json) và [nhật ký đối chiếu](eval/qa/cross_check_log.md) giúp truy từ kết luận về dự đoán và log. [Mục 7.3](#73-danh-sách-bàn-giao-ngày-20) liệt kê các hạng mục bàn giao. [Mục 7.4](#74-kết-quả-đối-chiếu-và-cách-tái-lập) hướng dẫn tái lập trên CPU. Việc nghiệm thu slide và báo cáo nằm ngoài lần kiểm tra này.

Mục 1 lưu số liệu lịch sử tại thời điểm bàn giao tuần 1. Dùng [thống kê hiện hành](eval/data/split_summary.json) cho các lượt tuần 2–3.

## 1. Kết quả tuần 1 và việc cần hoàn tất

### 1.1. Đầu ra dùng tiếp từ ngày 1–7

Số liệu lấy từ [nghiệm thu Kaggle ngày 15/12/2026](docs/week1_kaggle_results.md) và [bản rà soát sau lọc](docs/week1_review.md). Ưu tiên bản sau lọc khi phân tích dev. Lưu riêng kết quả gốc để tái lập.

| Phụ trách | Đã hoàn thành | Đầu ra dùng tiếp |
|---|---|---|
| [TV1](docs/tv1_week1.md) | Đã viết ba câu hỏi ban đầu và đối chiếu nghiên cứu liên quan. Kiểm tra 60/60 trường hợp che nhãn trên 20 đoạn, chấm 1.000 đoạn bằng FP16 với cùng 64 token đích, tái tạo khớp 9/9 manifest. | `outputs/week1/scoring/full/` chứa điểm và token ID. `outputs/week1/selections/` chứa 9 manifest, mỗi bản 158–162 chuỗi và 65.536 token. |
| [TV2](docs/tv2_week1.md) | Thu thập Wikipedia tiếng Việt, lọc trùng, chia Belebele theo đoạn, sinh lỗi cố định, lưu nguồn và metadata. Đã có phiếu thứ nhất và danh sách loại tạm. | [Phiên bản dữ liệu](data/tv2/version.json), [ID và điều kiện còn dùng](data/tv2/active_manifest.jsonl), [nhật ký phân xử](data/tv2/adjudication.json). |
| [TV3](docs/tv3_week1.md) | Kiểm tra đầu vào cho 9 lượt chính. Lượng tử hóa, lưu và nạp lại thành công một bản thử `mixed_sensitive`, seed 17, 16 chuỗi, 6.525 token trên Tesla T4. | [Cấu hình AWQ](quant/config/awq_w4a16.json), `outputs/week1/quant_trial/`, log và dự toán GPU. Tách riêng thư mục chạy chính để tránh trùng tên S17. |
| [TV4](docs/tv4_week1.md) | Kiểm nhãn 20 câu, xử lý một câu dev có nhiều đáp án hợp lý. Chốt prompt và cách chấm A–D, chạy 6 lượt dev cho FP16 và AWQ thử. Sau lọc còn 1.070 dự đoán, đạt 156/156 kiểm tra. | [Cấu hình đánh giá](eval/config/eval.yaml), [thống kê dữ liệu](eval/data/split_summary.json), `outputs/week1_reviewed/per_item/` và kết quả đo tài nguyên. |

Các đường dẫn `outputs/` trỏ đến dữ liệu cục bộ. Khi chuyển máy, dùng gói `week1_acceptance_outputs.zip` và quy trình kiểm tra trong hai báo cáo trên. Dữ liệu minh họa trong `examples/` chỉ dùng để thử mã.

### 1.2. Quy mô sau lọc và kết quả thăm dò

Belebele tiếng Việt có 900 câu trên 488 đoạn. Nhóm chia theo đoạn trước khi sinh lỗi. Có 10 câu thiếu vị trí đảo hợp lệ. Bản tạm loại thêm ba câu gốc ở mọi điều kiện và một biến thể mất dấu. Giữ nguyên nhãn nguồn.

| Tập | Đoạn | Câu gốc trước lọc | Chuẩn sau lọc | Mất dấu | Đảo ký tự | ID chung cả ba |
|---|---:|---:|---:|---:|---:|---:|
| Dev | 98 | 180 | 179 | 179 | 177 | 177 |
| Test, vẫn khóa | 390 | 720 | 718 | 717 | 710 | 709 |

| Điều kiện dev | FP16 đúng | AWQ thử đúng | AWQ thử trừ FP16 (điểm phần trăm) |
|---|---:|---:|---:|
| Chuẩn | 129/179 (72,07%) | 108/179 (60,34%) | −11,73 |
| Mất dấu | 124/179 (69,27%) | 109/179 (60,89%) | −8,38 |
| Đảo ký tự | 129/177 (72,88%) | 106/177 (59,89%) | −12,99 |

**Vì sao cần theo dõi từng câu?** Ghép các tệp `fp16__seed-0__*__dev.csv` sau lọc theo `item_id`, kiểm tra cùng đoạn và nhãn, rồi so sánh `pred` giữa câu chuẩn và từng biến thể. Mẫu số của câu chuẩn thay đổi theo số cặp hợp lệ.

| Lỗi | Cặp | Đúng trước → sau | Đúng → sai | Sai → đúng | Đổi sang đáp án sai khác | Tổng đổi đáp án |
|---|---:|---:|---:|---:|---:|---:|
| Mất dấu | 179 | 129 → 124 | 8 | 3 | 1 | 12 (6,70%) |
| Đảo ký tự | 177 | 128 → 129 | 6 | 7 | 0 | 13 (7,34%) |

Khi đảo ký tự, FP16 đúng thêm một câu xét trên tổng số, nhưng có sáu câu chuyển từ đúng sang sai. Kết quả dev này gợi ý phân tích biên đáp án và tính nhất quán ở RQ1. Checkpoint thử chỉ dùng khoảng 10% ngân sách, chưa có đối chứng R tương ứng. Chưa thể kết luận về hiệu quả của S.

### 1.3. Hoàn tất kiểm duyệt và bảo toàn kết quả đã có

1. **Kiểm nghĩa.** Theo [quyết định ngày 14](eval/qa/day14_team_decision.md), nhóm hủy lượt đọc độc lập bổ sung và dùng hai phiếu hiện có. Mẫu gồm 17 cặp dev và 83 cặp test, 50 cặp mỗi loại lỗi. Nhóm chỉ dùng mẫu này để kiểm nghĩa, không dùng để chọn mô hình, chỉnh prompt hay tối ưu ngưỡng.
2. **Đối chiếu.** Hai phiếu [TV1](data/tv2/review_tv1.csv) và [TV2](data/tv2/review_tv2.csv) dùng chung nguồn đánh giá. Đối chiếu theo `pair_id` cho thấy 90/100 quyết định trùng nhau trước phân xử. Tỷ lệ này không đo mức đồng thuận giữa hai người đọc độc lập.
3. **Kết luận.** Dùng [kết quả phân xử](data/tv2/adjudication.json) ngày 27/12. Đã giải quyết đủ 10 bất đồng, giữ 87 và loại 13 cặp trong mẫu. Giữ nguyên [bản dữ liệu đã khóa](data/tv2/version.json), nhãn và danh sách loại.
4. **Bảo toàn kết quả.** Dùng lại Parquet, dự đoán dev và thống kê đã đối chiếu. Nếu dữ liệu thay đổi, áp dụng bảng dưới đây. Quyền chấm test được quyết định riêng ở mục 6.

| Phạm vi thay đổi | Cách xử lý |
|---|---|
| Chỉ thay danh sách giữ hoặc loại | Lọc lại các dự đoán có sẵn theo ID nếu đầu vào, nhãn, prompt và mô hình khớp. Tính lại các bảng, giữ bản gốc. |
| Đổi nội dung câu hỏi, biến thể đánh giá hoặc prompt | Tạo phiên bản mới, chấm lại phần bị ảnh hưởng cho mọi cấu hình liên quan. Giữ điểm và manifest nếu kho hiệu chuẩn, mô hình và tokenizer không đổi. |
| Đổi kho, lỗi trên kho, tokenizer hoặc cách tính điểm | Chấm lại phần bị ảnh hưởng, tạo và soát lại manifest. Chạy lại checkpoint và đánh giá phụ thuộc vào đầu vào đã thay đổi. |

## 2. Thiết kế và câu hỏi nghiên cứu

### 2.1. Bốn cấu hình

F là mô hình ngôn ngữ lớn (LLM) gốc. C, R và S là các bản lượng tử hóa trọng số 4-bit bằng AWQ. Ký hiệu C17, R17 và S17 chỉ ba bản chính với seed chọn mẫu 17, tương tự cho 42 và 2026.

| Ký hiệu | ID trong mã | Dữ liệu hiệu chuẩn | Số bản |
|---|---|---|---:|
| F | `fp16` | Mô hình gốc dùng chung cho mọi so sánh. Seed 0 là mã tham chiếu. | 1 |
| C | `clean_random` | Chọn ngẫu nhiên 65.536 token văn bản chuẩn. | 3 |
| R | `mixed_random` | Chọn ngẫu nhiên 32.768 token chuẩn, 16.384 token từ đoạn mất dấu, 16.384 token từ đoạn đảo ký tự. | 3 |
| S | `mixed_sensitive` | Giữ đúng phần chuẩn và hạn ngạch của R. Với mỗi loại lỗi, lấy ngẫu nhiên trong 25% đoạn có điểm nhạy cao nhất của từng nhóm nguồn. | 3 |

- **Mô hình.** `Qwen/Qwen2.5-1.5B-Instruct`, revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` cho mô hình và tokenizer. F chạy FP16 với SDPA. TV3 dùng AWQ W4A16 qua `llmcompressor`, BF16 khi tìm tỷ lệ, SDPA, nhóm 128, đối xứng, `duo_scaling=both`, bỏ qua `lm_head`. Ghi dtype thực khi nạp lại từng checkpoint.
- **Seed.** [Bộ tạo lỗi](vi_typo_calib/noise.py) kết hợp seed cố định 17 với ID mẫu và loại lỗi để giữ nguyên biến thể giữa các lượt. [Bộ chọn mẫu](vi_typo_calib/selection.py) dùng ba seed 17, 42 và 2026 để chọn dữ liệu hiệu chuẩn. Trong mỗi lượt, [bộ chạy AWQ](quant/awq_runner.py) cũng truyền seed của manifest cho `torch.manual_seed` và giữ nguyên thứ tự mẫu khi hiệu chuẩn.
- **Chọn mẫu.** Trong nguồn `viwiki`, S có 250 ứng viên cho mỗi loại lỗi. Xếp theo điểm nhạy giảm dần, dùng ID khi bằng điểm rồi lấy mẫu không hoàn lại trong từng loại. Kiểm tra mức trùng giữa các seed và phân bố độ dài, số lần sửa của R và S.
- **Ngân sách.** Tỷ lệ 50/25/25 tính theo token của các đoạn thuộc mỗi điều kiện. Đếm sau cắt, loại padding, tối đa 512 token/chuỗi. [Bộ chọn mẫu](vi_typo_calib/selection.py) chỉ cắt đuôi phần tiếp nối nếu cần, giữ nguyên phần đầu và ít nhất một token đích. TV3 dùng trực tiếp `token_ids` theo [hợp đồng dữ liệu](docs/data_contract.md).

### 2.2. Giả thuyết và phép đo

[Ba câu hỏi tuần 1](docs/tv1_week1.md) tập trung vào chênh lệch so với FP16, vai trò của hỗn hợp và cách chọn mẫu. Bản này giữ các phép so sánh đó ở RQ2–RQ3 và bổ sung phân tích ngôn ngữ ở RQ1. **H1a, H1b và cách tổng hợp chỉ số được cụ thể hóa sau khi xem dev**, trước khi chấm test. Ghi phiên bản và ngày chốt của các quyết định này.

| Câu hỏi | Giả thuyết có hướng | Phép đo | Phụ trách |
|---|---|---|---|
| RQ1. Lỗi ảnh hưởng thế nào đến việc hiểu câu hỏi của F? | **H1a.** Mất dấu làm giảm trung bình biên của nhãn đúng. | Trung bình $m_F(q)-m_F(T(q))$ dương trên các cặp mất dấu. Báo thêm đảo ký tự, đổi đáp án và tính nhất quán. | TV2, TV4 |
| RQ1. Thay đổi cách tách token có liên hệ với thay đổi dự đoán? | **H1b.** Mức tăng tương đối số token có tương quan thuận với mức giảm biên nhãn đúng. | Spearman giữa $r_T(q)$ và $m_F(q)-m_F(T(q))$ lớn hơn 0, xét riêng từng lỗi. | TV1, TV2, TV4 |
| RQ2. Sau lượng tử hóa, nhiễu có làm giảm độ chính xác nhiều hơn? | **H2.** Mức giảm của C lớn hơn F. Kiểm tra thêm liệu trộn dữ liệu nhiễu có thu hẹp mức giảm. | $D_C^T-D_F^T>0$ theo từng lỗi. Báo thêm $D_C^T-D_R^T$ và khoảng cách với F. | TV3, TV4 |
| RQ3. Chọn theo độ nhạy có giúp trả lời đúng nhiều câu nhiễu hơn chọn ngẫu nhiên? | **H3.** S có độ chính xác trung bình trên hai lỗi cao hơn R. | **Chỉ số chính duy nhất $G>0$**. Đối chiếu $B_T$, độ chính xác câu chuẩn và chi phí chọn mẫu. | TV1, TV4 |

Mục 3 định nghĩa các công thức CT01–CT09. Mục 4 quy định CT10 và cách kết luận. Đóng góp dự kiến là kiểm chứng tiêu chí chọn mẫu trên tiếng Việt, phân tích hành vi đọc hiểu và công bố quy trình tái lập. Giới hạn kết luận trong phạm vi mô hình, phương pháp AWQ, nguồn văn bản và hai kiểu lỗi đã thử.

## 3. Cơ sở lý thuyết và phương pháp

Các nhãn CT01–CT10 là ký hiệu của nhóm. Phần **theo nguồn** nêu kết quả đã công bố, **suy ra** trình bày biến đổi toán học và **nhóm quy ước** nêu lựa chọn cần kiểm chứng. Số trong ngoặc vuông dẫn đến mục 8. Khi trình bày, tập trung vào CT02–CT05, CT07, CT09–CT10. CT01 và CT06 bổ trợ cho cách diễn giải. CT08 là phân tích cơ chế được ưu tiên khi đủ GPU.

### CT01 · Kênh nhiễu và lỗi tiếng Việt · TV2

**Bối cảnh.** Mô hình kênh nhiễu [1] dùng quy tắc Bayes $\hat x=\arg\max_x P(\tilde x\mid x)P(x)$ để suy ra văn bản dự định viết $x$ từ bản quan sát $\tilde x$. Nhóm nghiên cứu chiều tạo nhiễu $\tilde x=T(x)$ trên văn bản đã biết. Các tỷ lệ dưới đây là quy ước mô phỏng, chưa phản ánh tần suất gõ sai thực tế.

**Giữ quy tắc tuần 1** theo [mã tạo lỗi](vi_typo_calib/noise.py). Văn bản ở dạng NFC. Đơn vị sửa là chuỗi chữ cái viết thường, có thể chỉ là một tiếng của từ đa tiếng [2]. Bỏ qua số, chuỗi chứa chữ hoa và vùng tên riêng được bảo vệ. Lưu số vị trí đủ điều kiện, vị trí đã sửa và tỷ lệ thực trong `noise_metadata`.

| Biến thể | Tỷ lệ mục tiêu $p$ | Điều kiện và thao tác |
|---|---:|---|
| `strip_diacritics` | 10% | Chọn đơn vị có dấu. Bỏ dấu thanh và dấu chữ, gồm chuyển đ thành d. Phân tích trường hợp có nhiều cách phục hồi dấu [3]. |
| `swap_adjacent` | 5% | Chọn đơn vị dài ít nhất bốn ký tự và có ít nhất hai ký tự khác nhau. Đổi chỗ một cặp ký tự khác nhau đứng liền nhau. |

Với từng đoạn hoặc câu hỏi và từng loại lỗi, gọi $k$ là số đơn vị đủ điều kiện. Nếu $k>0$, số đơn vị được sửa là $\max(1,\lfloor kp+0{,}5\rfloor)$. Khi $k=0$, đánh dấu thiếu biến thể. Trên Belebele, nhóm chỉ sửa câu hỏi và giữ nguyên đoạn đọc, lựa chọn cùng nhãn.

**Tỷ lệ thực tế** bằng tổng số đơn vị đã sửa chia cho tổng số đơn vị đủ điều kiện của từng loại lỗi. [Thống kê](data/tv2/week3/test_summary.json) dùng toàn bộ kho hiệu chuẩn và các câu hỏi Belebele trước khi lọc. Trên câu hỏi ngắn, quy tắc sửa ít nhất một lần có thể làm tỷ lệ thực tế vượt xa mức mục tiêu. Chẳng hạn, nếu chỉ có bốn đơn vị đủ điều kiện đảo ký tự, sửa một đơn vị tương ứng với 25%.

| Dữ liệu | Mất dấu | Đảo ký tự |
|---|---:|---:|
| Kho hiệu chuẩn (1.000 đoạn) | 16.556/164.965 (10,04%) | 4.029/79.897 (5,04%) |
| Dev (180 câu hỏi) | 228/2.207 (10,33%) | 178/1.022 (17,42%) |
| Test (720 câu hỏi) | 968/9.102 (10,64%) | 712/4.141 (17,19%) |

### CT02 · Bảo toàn nghĩa và kiểm thử hành vi · TV2, TV4

**Theo nguồn.** Ribeiro và cs. (2020) [4], §2.2, phân biệt phép thử bất biến (INV) và phép thử kỳ vọng có hướng (DIR). Nguyen và cs. [2] và Le-Hong [3] giải thích đặc điểm tách tiếng và nhập nhằng khi viết thiếu dấu.

**Nhóm quy ước.** Với đoạn văn $p$, câu hỏi $q$, lựa chọn $O$ và nhãn đúng $y$, điều kiện giữ một biến thể nhiễu là

$$
y(p,q,O)=y(p,T(q),O).
$$

Đây là nhận định về nhãn của con người. Việc mô hình dự đoán giống nhau trên hai đầu vào là một kết quả cần đo. Không thể dùng tính nhất quán của mô hình để quyết định giữ câu nào.

*Ví dụ tự soạn.* Thư viện mở lúc 8 giờ, đóng lúc 17 giờ. “Thư viện đóng cửa lúc mấy giờ?” và “Thư viện dong cửa lúc mấy giờ?” cùng có đáp án 17 giờ. Khi thay “đóng” bằng “mở”, đáp án phải chuyển thành 8 giờ. Một hệ thống luôn chọn 17 giờ sẽ trượt phép thử cuối.

**Phép thử hành vi bổ sung.** Mỗi thành viên soạn 5 nhóm câu ngoài Belebele, mỗi nhóm có câu chuẩn, mất dấu, đảo ký tự và một câu đổi nghĩa có đáp án mới. TV2 duyệt nhãn, cân bằng vị trí đáp án và khóa 20 nhóm trước test. Với F và C/R/S seed 17, báo tỷ lệ đúng đồng thời trên từng cặp chuẩn–lỗi (INV) và chuẩn–đổi nghĩa (DIR), kèm số nhóm. Chấm riêng 80 đầu vào × 4 mô hình, tối đa 320 dự đoán. Không gộp vào $G$.

### CT03 · Độ thay đổi số token và tương quan hạng · TV2, TV1

**Động cơ từ nguồn.** Chai và cs. (2024) [5], §5, nghiên cứu ảnh hưởng của biến đổi ở cấp ký tự và token. **Nhóm quy ước** đo thay đổi tương đối bằng công thức dưới đây, ký hiệu TIR trong đề tài. Không gán công thức này cho Chai và cs.

$$
r_T(u)=\frac{N(T(u))-N(u)}{N(u)},\qquad N(u)=\text{số token của }u,\quad N(u)>0.
$$

Dùng tokenizer đã chốt, không thêm token đặc biệt. Ở kho ứng viên, $u=x$ là phần đầu văn bản. Ở Belebele, $u=q$ chỉ là câu hỏi. Tính lại từ văn bản câu hỏi, tránh dùng `n_prompt_tokens` của cả prompt. Số token giữ nguyên vẫn có thể đi kèm đổi ID token. Ví dụ 10 thành 12 token tương ứng $r_T=0{,}2$.

**Theo nguồn và áp dụng.** Zar (2014) [17] trình bày tương quan Spearman dưới dạng tương quan Pearson trên hạng. Nhóm dùng hạng trung bình khi có giá trị trùng nhau,

$$
\rho_s(a,b)=\operatorname{corr}_{Pearson}\big(\operatorname{rank}(a),\operatorname{rank}(b)\big).
$$

Trên các đoạn ứng viên, xét $a=r_T(x)$ và $b=s_T(x,t)$ ở CT05. Trên câu hỏi, xét $a=r_T(q)$ và $b=m_F(q)-m_F(T(q))$ ở CT09. Tính riêng từng loại lỗi, không ghép hai kho khác ID. Nếu một biến hằng, ghi “không xác định”. Tương quan chỉ là bằng chứng liên hệ.

### CT04 · Mô hình ngôn ngữ tự hồi quy và mất mát · TV1

**Theo nguồn.** Bengio và cs. (2003) [6], tr. 1138 và 1141–1142, dùng quy tắc chuỗi và log-likelihood trung bình. Với phần đầu $x$, phần tiếp nối $t=(t_1,\ldots,t_L)$, nhóm áp dụng cho token của F và lấy dấu âm để có NLL trung bình

$$
P_F(t\mid x)=\prod_{i=1}^{L}P_F(t_i\mid x,t_{<i}),\qquad
\ell_F(t\mid x)=-\frac{1}{L}\sum_{i=1}^{L}\log P_F(t_i\mid x,t_{<i}).
$$

**Triển khai đã kiểm tra.** [Cấu hình TV1](configs/tv1_week1.json) dùng văn bản thô, mô hình đóng băng, log tự nhiên, NLL tính bằng FP32 theo nat/token. Tách $t$ một lần, ghép cùng 64 token ID sau từng phần đầu được tokenize riêng. Che nhãn của phần đầu và padding, giữ attention trên phần đầu. Vị trí cuối phần đầu dự đoán token đầu tiên của $t$. Giới hạn 512 token áp dụng cho cả chuỗi. Bước tính điểm luôn dùng đủ 64 token đích.

### CT05 · Điểm nhạy dùng chọn dữ liệu · TV1

**Nghiên cứu liên quan.** Moore và Lewis (2010) [7], §2 tr. 221, xếp hạng câu bằng hiệu cross-entropy giữa hai mô hình khác miền. Fernandes và cs. (2021) [8], §3.1, đo thay đổi log-xác suất của cùng bản dịch khi thêm hoặc bỏ ngữ cảnh, có thiết lập dùng chung một mô hình.

**Nhóm quy ước rồi suy ra.** Lấy hiệu NLL của cùng phần tiếp nối dưới hai ngữ cảnh. Thay CT04 vào định nghĩa và dùng quy tắc trừ logarit.

$$
\begin{aligned}
s_T(x,t)&=\ell_F(t\mid T(x))-\ell_F(t\mid x)\\
&=\frac{\log P_F(t\mid x)-\log P_F(t\mid T(x))}{L}\\
&=\frac{1}{L}\log\frac{P_F(t\mid x)}{P_F(t\mid T(x))}.
\end{aligned}
$$

Điểm dương nghĩa là F gán xác suất thấp hơn cho cùng phần tiếp nối sau khi thêm lỗi. Ví dụ NLL từ 1,8 lên 2,1 cho $s_T=+0{,}3$ nat/token. Giữ cả điểm âm. Cần bảo toàn đúng biến thể đã chấm khi đóng gói cho AWQ. Nếu gọi lại bộ sinh lỗi với seed khác, mẫu đưa vào AWQ có thể khác mẫu được xếp hạng.

**Phạm vi đóng góp.** Nhóm vận dụng ý tưởng chênh lệch cross-entropy [7] và so cùng đầu ra dưới hai ngữ cảnh [8] trên một mô hình FP16. Ngưỡng 25% và cách pha trộn là lựa chọn thực nghiệm. Trên kho tuần 1, điểm trung bình khi mất dấu là +0,03333 nat/token (758/1.000 đoạn dương), khi đảo ký tự là +0,00658 (613/1.000 đoạn dương). Các số này mô tả F trên Wikipedia. Giá trị của việc chọn mẫu phải đo trên Belebele bằng S so với R.

### CT06 · Khi nào điểm nhạy liên hệ với phân kỳ KL? · TV1

**Suy ra từ [9, 10].** Với $x,T(x)$ cố định và các chuỗi dài $L$, đặt $P(t)=P_F(t\mid x)$ và $Q(t)=P_F(t\mid T(x))$. Lấy kỳ vọng CT05 theo $t\sim P$ cho ta đẳng thức sau.

$$
\mathbb E_{t\sim P}[s_T(x,t)]=\frac{1}{L}\sum_t P(t)\log\frac{P(t)}{Q(t)}
=\frac{D_{\mathrm{KL}}(P\|Q)}{L}.
$$

Phần tiếp nối thực tế do tác giả văn bản viết. Vì vậy nhóm báo chênh lệch NLL quan sát được, tránh gọi điểm từng đoạn hoặc trung bình kho là KL của hai phân phối mô hình.

### CT07 · Sai số lượng tử hóa và mục tiêu AWQ · TV3, TV1

**Suy ra bằng đại số.** Với ma trận trọng số $W$, các cột của $X$ là activation đầu vào, $Q_4$ gồm lượng tử hóa và khôi phục giá trị để so trong cùng không gian số thực. Khi chưa thêm phép đổi tỷ lệ, sai số bình phương của lớp là

$$
\|WX-Q_4(W)X\|_F^2 = \|(W-Q_4(W))X\|_F^2.
$$

**Theo nguồn.** Lin và cs. [11], §3.2, phương trình (4)–(5). Dùng $D=\operatorname{diag}(d)$ để phân biệt hệ số tỷ lệ $d$ với điểm chọn mẫu $s_T$. Viết lại mục tiêu ở (4) và miền tìm kiếm ở (5) cho W4A16

$$
\mathcal L(d)=\left\|Q_4(WD)D^{-1}X-WX\right\|,\qquad
d^\star=\arg\min_d\mathcal L(d).
$$

$$
a_j=\frac1n\sum_{i=1}^n |X_{ji}|,\quad
d=a^\alpha,\quad
\alpha^\star=\arg\min_{\alpha\in[0,1]}\mathcal L(a^\alpha).
$$

Lũy thừa áp dụng riêng cho từng kênh. Bài báo tìm trên lưới. Khi dùng bình phương chuẩn Frobenius rồi chia cho số cột $n$, nhóm có sai số bình phương trung bình theo vector đầu vào. Đó là diễn giải thực nghiệm khi chọn chuẩn Frobenius. Đối chiếu công thức bài báo với cấu hình thực chạy ở mục 2.1, nhất là `duo_scaling=both`, cách tìm tỷ lệ và cắt trọng số.

**Khoảng trống cần kiểm chứng.** Điểm CT05 đo hành vi dự đoán cuối. CT07 đo sai số ở một lớp. Không có đẳng thức buộc điểm CT05 lớn phải làm CT07 tốt hơn. AWQ §5.3 ghi nhận mức nhạy tương đối thấp với một số thay đổi nguồn dữ liệu. Vì vậy R và S có thể gần điểm nhau.

### CT08 · Phân tích activation khi đủ GPU · TV1, TV3

**Câu hỏi cơ chế.** Nếu S chọn được các ngữ cảnh gần với câu hỏi có lỗi hơn trong không gian activation của F, độ tương đồng giữa S và dev nhiễu có thể cao hơn giữa R và cùng tập dev đó. Đây là phân tích bổ sung ưu tiên sau khi bảo đảm đủ tài nguyên cho chín lượt chính và đánh giá cuối.

**Theo nguồn và nhóm quy ước.** Trị tuyệt đối trung bình theo kênh đến từ [11, (5)]. He và cs. [12] là động cơ xét tính đại diện và đa dạng. Cosine là phép đo chuẩn [18]. Cách ghép chúng dưới đây do nhóm lựa chọn.

$$
a_{D,j}^{(l)}=\frac{1}{n_D}\sum_{i\in D}|h_{ij}^{(l)}|,\qquad
\operatorname{cos}(a,b)=\frac{a^\top b}{\|a\|_2\|b\|_2}.
$$

Chọn trước ba lớp đại diện đầu, giữa và cuối trên dev, ghi chỉ số lớp và lấy đầu vào phép chiếu truy vấn của F. Với $D$ là tập vị trí token hợp lệ, cộng trị tuyệt đối theo kênh và chia cho số token $n_D$, bỏ padding. Tính riêng cho R, S từ các chuỗi hiệu chuẩn và cho từng loại lỗi dev tại vị trí câu hỏi trong prompt. So cùng lớp, seed và tập đích.

$$
\Delta_{\cos}^{(l,T)}=\operatorname{cos}(a_S^{(l)},a_{\mathrm{dev},T}^{(l)})
-\operatorname{cos}(a_R^{(l)},a_{\mathrm{dev},T}^{(l)}).
$$

Chạy cặp R17/S17 trước, mở rộng cùng cặp cho các seed khác khi đủ tài nguyên. Báo từng lớp, từng lỗi và các seed đã đo. Vector bằng 0 cho kết quả không xác định. Nêu khác biệt về miền, độ dài và định dạng prompt. Cosine của vector trung bình chỉ cho biết mức tương đồng theo phép đo này, chưa giải thích quan hệ nhân quả hay thay thế kiểm định H3.

### CT09 · Điểm đáp án, biên phân loại và điều kiện giữ quyết định · TV4

**Theo nguồn.** Bandarkar và cs. [13], Phụ lục A.4.2, chọn nhãn A–D có xác suất cao nhất trong đánh giá có ví dụ trong ngữ cảnh. Nhóm áp dụng quy tắc chấm này trong mẫu chat cố định của Qwen. Với prompt $u$ và chuỗi token nhãn $c_j$, dùng CT04 để tính

$$
z^M_j=\sum_{k=1}^{|c_j|}\log P_M(c_{j,k}\mid u,c_{j,<k}),\qquad
\hat y_M=\arg\max_j z^M_j.
$$

**Triển khai TV4.** Giữ mẫu chat `belebele-vi-mc-v1`, bốn nhãn A–D không có khoảng trắng đầu, mỗi nhãn một token theo [kiểm tra tokenizer](eval/qa/label_token_check.md). Dùng log-xác suất FP32, không cộng điểm token prompt. Kiểm tra các trường hợp hòa, thiếu điểm hoặc prompt bị cắt. Nếu cần NLL trắc nghiệm, chuẩn hóa trên bốn lựa chọn bằng $\mathrm{NLL}_4=\log\sum_j\exp(z_j^M)-z_y^M$.

**Phân biệt hai loại biên.** Với nhãn đúng $y$, Bartlett, Foster và Telgarsky [14], §3.1, định nghĩa biên đa lớp. Với $i^\star,j^\star$ là hạng nhất và nhì của F, Yang và cs. [15], §3.2, dùng biên giữa hai phương án đứng đầu.

$$
m_M=z_y^M-\max_{j\ne y}z_j^M,\qquad
\gamma_F=z_{i^\star}^F-z_{j^\star}^F,\qquad
\delta=\|z^{4b}-z^F\|_\infty.
$$

- **Biên nhãn đúng.** Theo Bổ đề A.3 của [14], $|m_{4b}-m_F|\le 2\delta$. Cũng có thể thấy trực tiếp vì điểm đúng giảm tối đa $\delta$ trong khi đối thủ mạnh nhất tăng tối đa $\delta$. Do đó $m_F>2\delta$ bảo đảm bản 4-bit trả lời đúng.
- **Biên hai lựa chọn đầu.** Mệnh đề 1, §3.2 và Mệnh đề 3, §C.2 của [15] cho điều kiện $\delta<\gamma_F/2$ bảo toàn dự đoán đứng đầu. Nếu F sai, bản 4-bit có thể giữ nguyên đáp án sai. Hai loại biên bằng nhau khi F chọn đúng và không hòa điểm.

Ví dụ nhãn đúng là B, điểm A–D của F lần lượt là $(-1{,}2,-1{,}8,-3,-4)$. Khi đó $m_F=-0{,}6$ còn $\gamma_F=0{,}6$. Nếu $\delta=0{,}1$, bản 4-bit vẫn chọn A. Điều kiện này chỉ đủ, không cần thiết. Phải có cả hai bộ điểm mới biết $\delta$ thực tế.

Với H1a và H1b, dùng **biên nhãn đúng** $m_F$ trên từng cặp. Viết gọn $m_F(q)$ cho biên của prompt đầy đủ chứa câu hỏi $q$. Đặt $\Delta m_i^T=m_F(q_i)-m_F(T(q_i))$. Giá trị dương nghĩa là lợi thế của nhãn đúng giảm. Báo cả trường hợp biên giảm nhưng đáp án chưa đổi.

## 4. CT10 · Chỉ số báo cáo và thống kê

### 4.1. So sánh ghép cặp

**Quy ước trong đề tài.** Tính riêng từng lỗi $T$ trên tập $I_T$ gồm các ID có cặp hợp lệ. Cùng một mẫu số cho mọi cấu hình, kể cả khi chấm bản chuẩn đi kèm. Đặt $n_T$ bằng số cặp và $\mathbf1$ là hàm chỉ báo.

$$
A_M^T=\frac{1}{n_T}\sum_{i\in I_T}\mathbf1[\hat y_M(T(q_i))=y_i],\qquad
A_M^{0,T}=\frac{1}{n_T}\sum_{i\in I_T}\mathbf1[\hat y_M(q_i)=y_i].
$$

$$
D_M^T=A_M^{0,T}-A_M^T,\qquad
QG_M^T=A_F^T-A_M^T,\qquad
CR_M^T=\frac1{n_T}\sum_{i\in I_T}\mathbf1[\hat y_M(q_i)=\hat y_M(T(q_i))].
$$

$D$ là mức giảm do nhiễu, $QG$ là khoảng cách với FP16, $CR$ là tỷ lệ nhất quán theo ý tưởng INV [4]. Các hiệu số và quy tắc gộp dưới đây do nhóm chọn cho thí nghiệm. Nhân chênh lệch tỷ lệ với 100 khi báo cáo bằng điểm phần trăm.

| So sánh | Giá trị dương cho biết điều gì? |
|---|---|
| $D_C^T-D_F^T$ | Mô hình lượng tử hóa bằng dữ liệu sạch chịu ảnh hưởng lớn hơn F khi thêm lỗi. |
| $D_C^T-D_R^T$ | Trộn văn bản lỗi làm giảm mức suy giảm so với chỉ hiệu chuẩn trên văn bản sạch. |
| $G_T=A_S^T-A_R^T$ | Chọn theo độ nhạy giúp trả lời đúng nhiều câu có lỗi hơn. |
| $B_T=D_R^T-D_S^T$ | Mức giảm từ đầu vào sạch sang có lỗi nhỏ hơn ở S. |

Với mỗi lỗi, dùng cùng danh sách ID đã khóa cho F, C, R, S và mọi seed. Nếu thiếu dự đoán trên ID hợp lệ, kiểm tra và chạy bù. Khi so trực tiếp mất dấu với đảo ký tự, dùng giao ID của cả ba điều kiện. Báo riêng độ chính xác trên toàn bộ câu chuẩn. Tỷ lệ đổi đáp án là $1-CR_M^T$. Tách đúng → sai, sai → đúng và sai → sai khác đáp án. Dự đoán nhất quán vẫn có thể sai ở cả hai lần.

### 4.2. Chỉ số chính và cách kết luận

**Chỉ số chính của H3 là $G$.** Tính riêng chênh lệch S trừ R cho mỗi seed $b$. Hai loại lỗi có trọng số bằng nhau dù số cặp hợp lệ khác nhau. Mỗi seed cũng có trọng số bằng nhau.

$$
G=\frac{1}{3}\sum_{b\in\{17,42,2026\}}\frac{G_{\text{mất dấu},b}+G_{\text{đảo},b}}{2}.
$$

Báo cả từng loại lỗi, từng seed, trung bình và độ lệch chuẩn mẫu qua ba seed. Kiểm tra $B_T=G_T-(A_S^{0,T}-A_R^{0,T})$. Ví dụ giả định, R đạt 60% sạch và 52% nhiễu, S đạt 63% sạch và 54% nhiễu. Quy đổi sang điểm phần trăm, $100G_T=+2$ và $100B_T=-1$. S làm đúng nhiều câu nhiễu hơn, song mức giảm so với câu chuẩn lớn hơn.

**Bootstrap ghép cặp theo đoạn văn.** Dựa trên cách ghép cặp của Koehn [16, §6], lấy mẫu có hoàn lại đúng số đoạn của tập đánh giá. Giữ đủ số lần xuất hiện của đoạn được rút lặp, mọi câu, biến thể, cấu hình và seed đi kèm. Mỗi lần tính lại mẫu số từng lỗi và $G$ từ các câu. Chạy 5.000 lần với seed thống kê 2026 theo [biên bản ngày 14](eval/qa/day14_team_decision.md). Lấy phân vị 2,5% và 97,5% để lập khoảng tin cậy 95%. Khoảng này phản ánh bất định theo mẫu đoạn văn với ba seed đã chạy.

| Khoảng tin cậy 95% của $G$ | Kết luận cho H3 trên phạm vi đã thử |
|---|---|
| Nằm hoàn toàn trên 0 | Có bằng chứng ủng hộ S về độ chính xác trên câu nhiễu. Xem thêm $B_T$ và câu chuẩn trước khi kết luận về khả năng chống chịu lỗi. |
| Chứa 0 | Chưa đủ bằng chứng xác định chiều khác biệt. Không suy ra hai cách tương đương. |
| Nằm hoàn toàn dưới 0 | Kết quả đi ngược H3. Phân tích các câu S làm sai trong khi R làm đúng, đối chiếu từng lỗi và seed. |

**Các phân tích bổ trợ.** Báo trung bình $\Delta m^T$ cho H1a, Spearman cho H1b và chênh lệch mức giảm cho H2, kèm số cặp và khoảng tin cậy theo cụm như trên. Tính lại hạng trong mỗi mẫu bootstrap. Ghi số lần không xác định nếu có biến hằng. Nêu rõ các phân tích theo lỗi, độ dài, mức thay đổi token và biên F dùng để giải thích kết quả. Không chọn lại chỉ số chính theo kết quả test.

H1a và H1b dùng một bộ điểm F chung. Với H2, tính hiệu trong từng seed rồi lấy trung bình qua các seed cho từng loại lỗi. So sánh C với F phản ánh cả quy trình lượng tử hóa và cấu hình số học khi chạy. Ghi rõ khác biệt FP16/BF16 khi diễn giải.

**Mở rộng sau CT08 nếu còn thời gian.** Trên kho độc lập với hiệu chuẩn và test, có thể khảo sát tương quan giữa $s_T$ và $q_T=\ell_C(t\mid T(x))-\ell_F(t\mid T(x))$. Hai hiệu chứa cùng hạng $\ell_F(t\mid T(x))$ với dấu trái nhau, có thể tạo tương quan do cách tính. Chỉ dùng để thăm dò.

## 5. Phân công và bàn giao

TV3 điều phối một phiên GPU Kaggle khoảng 16 GB VRAM, mỗi lượt có một người vận hành. TV4 quản lý bộ chấm và tổng hợp kết quả. Các thành viên còn lại phân tích bằng CPU và viết báo cáo trong thời gian máy chạy.

| Thành viên | Trách nhiệm và kiểm tra chéo | Phần trình bày |
|---|---|---|
| TV1 | Thiết kế RQ, CT04–06, kiểm tra chọn mẫu với TV3, cùng TV2 phân xử, lập bảng S so với R cùng TV4. | Slide 1–3, động cơ, nghiên cứu liên quan, điểm nhạy và giả thuyết. |
| TV2 | Dữ liệu, CT01–03, kiểm nghĩa, kiểm tra ID với TV4, phân tích hiện tượng mất dấu, bộ kiểm thử hành vi. | Slide 4–5, dữ liệu, lỗi tiếng Việt, kiểm nghĩa và sai lệch chọn mẫu. |
| TV3 | CT07–08 cùng TV1, kiểm manifest, chạy AWQ, lưu và nạp lại checkpoint, đo chi phí theo giao thức TV4. | Slide 6–7, cấu hình thực nghiệm, GPU và minh họa suy luận. |
| TV4 | CT09–10, kiểm checkpoint với TV3, tính thống kê, ghép biểu đồ, báo cáo, slide và nhật ký tái lập. | Slide 8–11, kết quả, độ bất định, hạn chế và kết luận. |

| Bàn giao | Hạn | Điều kiện nhận |
|---|---|---|
| TV1 → TV2, TV3 | Trước lượt chính tương ứng | ID mẫu, loại lỗi, seed, nguồn, điểm, token ID, thứ tự, hạn ngạch và mã kiểm tra khớp manifest. Không dùng dữ liệu thử. |
| TV2 → TV1, TV4 | Sau phân xử, trước khi chốt ngày 14 | Hai phiếu, tỷ lệ trùng trước phân xử, ID bị loại và lý do, số câu từng điều kiện, phiên bản và mã kiểm tra. |
| TV3 → TV4 | Sau từng lượt | Thư mục riêng theo phương pháp, seed và mã lượt. Có checkpoint, log nạp lại, revision, thư viện, phần cứng, cấu hình, thời gian, VRAM và mã kiểm tra. |
| TV4 → cả nhóm | Ngày 10, 14, 18 | Dự đoán theo `item_id`, `passage_id`, tập, điều kiện, mô hình, seed, nhãn, bốn điểm, đáp án và phiên bản prompt. Bảng phân tích ghép thêm biên, TIR và loại chuyển đáp án. |

## 6. Lịch thực hiện ngày 8–21

Tuần 1 đã được tổng kết ở mục 1. Hai tuần còn lại dự kiến **14 giờ/người/tuần**, tổng cộng 112 giờ công cho bốn người. Thời gian máy chạy tự động tính riêng. Ưu tiên khóa dữ liệu, đối chứng C/R/S đủ ngân sách và kiểm tra bộ chấm. Mục tiêu theo ngày có thể điều chỉnh theo tốc độ thực và quota.

### Tuần 2 · Hoàn tất kiểm duyệt, chạy 9 checkpoint và khóa giao thức

| Ngày | Giờ/người | TV1 · Phương pháp | TV2 · Dữ liệu | TV3 · AWQ và GPU | TV4 · Đánh giá |
|---|---:|---|---|---|---|
| 8 | 2,5 | Kiểm 9 manifest đã có, ưu tiên C17/R17/S17 và các ID chuẩn dùng chung. | Rà 100 cặp và ghi lý do cho từng quyết định. | Soát mã kiểm tra, dung lượng, quota. Chạy C17 đủ ngân sách, nạp lại, ghi chi phí. | Dùng dự đoán dev đã lưu để kiểm tra phép ghép ID, biên, bảng đổi đáp án ở mục 1.2. |
| 9 | 2 | Đối chiếu hai phiếu sau khi TV2 đọc xong. Rà tỷ lệ trùng quyết định và lý do bất đồng. | Kiểm tra kết quả phân xử, cập nhật nhật ký và khóa dữ liệu. | Chạy R17, nạp lại. Cập nhật dự toán bằng số đo C17. | Kiểm lại dữ liệu sau lọc, số cặp và dự đoán F. Chấm dev C17 và R17 theo lịch GPU. |
| 10 | 2 | Rà nhóm 25%, độ dài, số lần sửa, mức trùng giữa seed. Soạn 5 nhóm câu. | Kiểm 6 manifest còn lại, đối chiếu dữ liệu thực đưa vào AWQ. Soạn 5 nhóm câu. | Chạy S17, nạp lại và chấm dev cùng TV4. Soạn 5 nhóm câu. | Xác nhận đủ C/R/S seed 17 trên cùng bản dev. Soạn 5 nhóm câu. |
| 11 | 2 | Tính TIR và tương quan với điểm nhạy trên kho, tách từng lỗi. | Ghép 20 nhóm câu, rà nhãn và phân bố đáp án. | Khi vòng đầu hợp lệ, chạy C42, R42. Nạp lại và bàn giao từng bản. | Chấm dev, thử bootstrap theo cụm. Kiểm tra trường hợp rút lặp một đoạn. |
| 12 | 2 | Viết CT04–06. Chọn lớp và lập dự toán CT08 với TV3. | Hoàn thiện 80 đầu vào phụ. Tính TIR riêng câu hỏi dev, xác nhận ID với TV4. | Chạy S42, C2026. Kiểm log và dung lượng checkpoint. | Chấm dev, thử H1a/H1b và CT10. Kiểm tra $G$, $B_T$ bằng ví dụ giả định. |
| 13 | 2 | Đối chiếu R/S qua ba seed, viết nghiên cứu liên quan và giới hạn tính mới. | Kiểm số cặp, phiên bản, danh sách loại, giao ID, giấy phép và nguồn. | Chạy R2026, S2026. Kiểm tra đủ 9 thư mục và khả năng nạp lại. | Chấm dev còn lại, kiểm đủ dự đoán. Tự nạp lại một checkpoint và đối chiếu mẫu. |
| 14 | 1,5 | Chốt giả thuyết, phép đo, phân tích bổ sung và lịch sử thay đổi. | Xác nhận `frozen`, bàn giao manifest cuối và mã kiểm tra. | Chạy bù lỗi, kiểm tra bàn giao và hoàn tất CT08. | Chốt prompt, quy tắc chấm, seed bootstrap, mẫu số và kế hoạch biểu đồ. |

Các lượt AWQ chỉ dùng kho hiệu chuẩn đã kiểm tra, có thể chạy song song với việc rà soát câu hỏi. Nếu chưa phân xử xong, ghi rõ bản dev tạm khi kiểm tra kỹ thuật. Áp dụng mục 1.3 để đồng bộ toàn bộ kết quả dev trước khi chốt. Chỉ mở rộng từ seed 17 khi ba bản chính đều nạp được, có điểm hữu hạn và qua kiểm tra dev.

**Điều kiện trước lần chấm test đầu tiên** · Cả nhóm ghi biên bản ngày 14, lưu cùng cấu hình và mã phiên bản. Nếu thiếu một mục, giữ khóa test cho đến khi xử lý xong.

- [x] Đã chấp nhận [kết quả phân xử](docs/tv2_week2.md) cho 100 cặp. Bản `frozen` có 0 đoạn trùng dev/test. Hai phiếu dùng chung nguồn đánh giá.
- [x] Đủ 9 checkpoint chính, mỗi bản khớp manifest, nạp lại được và đã chấm dev. [TV4 nạp độc lập S17](eval/qa/week2_run_quality.md) và đối chiếu 56 câu, không có đáp án thay đổi.
- [x] Đã cố định model revision, tokenizer, tham số AWQ, seed, nguồn, tỷ lệ và cách chọn mẫu, biến thể, danh sách ID và quy tắc loại theo [bản kỹ thuật](eval/qa/day14_protocol_freeze.md).
- [x] Đã chốt [giao thức chung](eval/qa/day14_team_decision.md), gồm prompt, chấm điểm, xử lý hòa, ghép cặp, H1a–H3, $G$, $B_T$, TIR, biên nhãn đúng, CT08, bootstrap và INV/DIR.
- [x] Nhóm xác nhận đủ quota. TV3 điều phối GPU theo phân công.
- [x] [Quyết định mở test](configs/week3_test.json) ghi lúc 17 giờ 18 ngày 28/12/2026 (UTC+7). Người yêu cầu trực tiếp xác nhận và vận hành phiên đầu, ghi theo bí danh Git cục bộ `nengoiladang`. [Bộ chấm](eval/src/run_eval.py) dùng dữ liệu đã khóa, cấu hình test riêng và cờ `--allow_test`.

### Tuần 3 · Đánh giá, phân tích và bảo vệ

| Ngày | Giờ/người | TV1 · Phương pháp | TV2 · Dữ liệu | TV3 · AWQ và GPU | TV4 · Đánh giá |
|---|---:|---|---|---|---|
| 15 | 2 | Đọc các cặp R17/S17 cải thiện hoặc giảm chất lượng sau khi có kết quả. | Đối chiếu phiên bản, vị trí lỗi và số cặp hợp lệ. | Vận hành GPU cho F, C17, R17, S17, lưu log. | Chấm test các bản này trên ba điều kiện. Chấm riêng 80 đầu vào INV/DIR trên mỗi bản. |
| 16 | 2 | Phân tích ví dụ theo biên F và điểm nhãn, viết phần phương pháp. | Phân tích TIR, nhập nhằng khi khôi phục dấu và đổi đáp án. | Vận hành C42, R42, S42. Bắt đầu đo tài nguyên khi GPU rảnh. | Chấm ba bản seed 42, kiểm ghép cặp và bảng chuyển đáp án. |
| 17 | 2,5 | Đối chiếu ba seed, kiểm tra đánh đổi trên câu chuẩn, tổng hợp CT08 nếu có. | Rà ví dụ đổi nghĩa phát hiện muộn, ghi hạn chế và giữ tập chính đã khóa. | Vận hành C2026, R2026, S2026. Hoàn tất benchmark. | Chấm ba bản cuối, kiểm đủ ID, tính $G$, $B_T$, độ lệch chuẩn và khoảng tin cậy. |
| 18 | 2 | Đối chiếu bằng chứng với H1a, H1b, H2 và H3, kể cả kết quả âm. | Kiểm mẫu số từng cột, hoàn tất phần dữ liệu. | Đối chiếu log, bảng chi phí, cung cấp cấu hình tái lập. | Chạy lại đánh giá một checkpoint độc lập với TV3. Chốt bảng và ba biểu đồ. |
| 19 | 2 | Giao lý thuyết, phương pháp, thảo luận và đối chiếu trích dẫn. | Giao ví dụ có nguồn, kiểm nghĩa và tái lập một bước tiền xử lý. | Giao cấu hình, hướng dẫn chạy, bảng checkpoint và log. | Ghép báo cáo, viết kết quả, hạn chế và nhật ký tái lập. |
| 20 | 2 | Hoàn tất slide 1–3. Kiểm phát biểu về tính mới và KL. | Hoàn tất slide 4–5. Rà nguồn và gói dữ liệu. | Hoàn tất slide 6–7. Thử demo và chuẩn bị kết quả dự phòng. | Hoàn tất slide 8–11. Kiểm số liệu giữa báo cáo và slide, đóng gói. |
| 21 | 1,5 | Giải thích quan hệ giữa điểm nhạy và AWQ. | Trình bày các trường hợp nhập nhằng tiếng Việt. | Minh họa chạy mô hình và chi phí thực. | Trình bày độ bất định, kiểm tệp nộp và cùng nhóm diễn tập. |

## 7. Tài nguyên, dự phòng và nghiệm thu

### 7.1. Ngân sách GPU và khối lượng chấm

- **Dự toán ban đầu.** Lượt T4 tuần 1 mất 344,31 giây để chấm kho, 0,60 giây để chọn mẫu và 247,19 giây để lượng tử hóa bản thử. Ước tính ban đầu cho toàn kế hoạch là **13,17 giờ GPU, đã gồm 25% dự phòng**. Cập nhật sau C17 và sau cả vòng seed 17. Tính riêng thời gian còn lại của AWQ, lưu/nạp, dev, test, đo tài nguyên, tái lập và các phép thử bổ sung. Chỉ cộng dự phòng một lần.
- **Khối lượng test sau phân xử tuần 2.** Với F và chín bản chính, số dự đoán là $10\times(711+709+703)=21\,230$. Mỗi câu chuẩn chỉ cần chấm một lần trên mỗi mô hình rồi ghép với từng loại lỗi. Tách riêng 320 dự đoán INV/DIR và chi phí CT08.
- **Đo chi phí.** So F với C17, R17, S17 trên cùng GPU, cùng bộ 20 prompt cố định, 3 prompt khởi động và 3 lượt đo. Giữ chế độ sinh 64 token cho phép so tốc độ, ghi số token sinh thực tế. Báo VRAM sau nạp và đỉnh khi sinh, thời gian đến token đầu, tốc độ sinh sau token đầu, dtype và khác biệt backend. Tách chi phí chọn mẫu, hiệu chuẩn và suy luận.

### 7.2. Xử lý rủi ro

| Tình huống | Hành động |
|---|---|
| Hết phiên, thiếu VRAM hoặc lỗi số học | TV3 lưu tiến độ từng lượt, kiểm tra cấu hình và mã đầu vào trước khi tiếp tục. Thử giảm batch hoặc offload. Nếu ảnh hưởng phép so sánh, chạy lại các bản liên quan với cùng thiết lập. |
| Thiếu giờ GPU | Giữ ưu tiên cho đối chứng chính và kiểm tra tái lập. Thu hẹp bộ câu bổ sung, ưu tiên CT08 trên R17/S17 nếu còn giờ rồi mới mở rộng các seed. Nếu vẫn thiếu, bỏ CT08 trước khi thu hẹp thí nghiệm chính. |
| Buộc phải giảm quy mô chính | Quyết định trước test. Dùng cùng tập seed cho C/R/S, tính $G$ theo số seed thực tế, điều chỉnh báo cáo độ dao động. Nếu đổi ngân sách hoặc độ dài, áp dụng thống nhất và chạy lại phần liên quan. Công bố rõ giới hạn mới. |
| Nhiễu làm đổi nghĩa hoặc nhãn nguồn mơ hồ | Trước khi chấm test, xử lý theo mục 1.3. Sau khi xem kết quả, ghi nhận trường hợp mới trong phần hạn chế, không tùy chỉnh mẫu số để cải thiện kết quả. |
| S ngang hoặc kém R | TV1 và TV4 kiểm tra giao ID, độ dài, mật độ lỗi, biên nhãn đúng, phân bố điểm và chi phí chọn mẫu. Báo đầy đủ mọi seed, cả kết quả bất lợi. |

### 7.3. Danh sách bàn giao ngày 20

- [x] **TV1** đã đối chiếu [câu hỏi và phương pháp](docs/tv1_week1.md), [nguồn](data/tv1/references.bib), [mã chấm](vi_typo_calib/scoring.py) và [bộ chọn](vi_typo_calib/selection.py). Gói riêng chứa bảng điểm 1.000 đoạn và 9 manifest đã tái tạo, mỗi bản 65.536 token. Đã ghép [kết luận H1a–H3](data/tv1/week3/hypotheses.csv) với [ước lượng và khoảng tin cậy](eval/results/week3/effects.csv), rà [ví dụ R17/S17](data/tv1/week3/rs17_examples.csv) và tính lại [18 so sánh CT08 trên dev](eval/results/week3/ct08_dev.csv).
- [x] **TV2** đã kiểm [nguồn, giấy phép, cách chia và tạo lỗi](docs/tv2_week3.md), [phiếu TV1](data/tv2/review_tv1.csv), [phiếu TV2](data/tv2/review_tv2.csv), [phân xử](data/tv2/adjudication.json) và [dữ liệu đã khóa](data/tv2/version.json). Đã tái tạo biến thể cho 720 câu test gốc, đối chiếu [711 câu chuẩn, 709 cặp mất dấu và 703 cặp đảo](data/tv2/week3/test_summary.json). Có [96 ghi chú theo cặp](data/tv2/week3/test_observations.csv) cho 80 câu F đổi đáp án. Giữ nguyên nhãn và mẫu số.
- [x] **TV3** đã đóng gói [môi trường, lệnh chạy, log tài nguyên, hướng dẫn khôi phục và minh họa](docs/tv3_week3.md). [Bảng 9 checkpoint](data/tv3/week3/checkpoints.csv) ghi đường dẫn trong Output Kaggle tuần 2 và mã kiểm tra trọng số.
- [x] **TV4** đã đóng gói dự đoán từng câu, [mã phân tích](eval/scripts/tv4_week3.py), [bảng chuyển đáp án](eval/results/week3/paired_transitions.csv), [kết quả ghép cặp](eval/results/week3/effects.csv) và [ba biểu đồ](eval/results/week3/figures/) về độ chính xác theo lỗi, chênh lệch kèm khoảng tin cậy và chi phí.
- [x] **TV4** đã nạp lại S17 trong [phiên Kaggle riêng](eval/notebooks/tv4_week3_replay.ipynb) theo kế hoạch ngày 18. [Đối chiếu trên CPU](eval/results/week3/summary.json) khớp 2.123/2.123 đáp án và 8.492/8.492 điểm log-xác suất. Sai lệch tuyệt đối lớn nhất bằng 0, dưới ngưỡng 0,01.
- [x] **Cả nhóm** đã đối chiếu 10 bảng tuần 3, 14.120 dòng ghép cặp, 732 kiểm tra QA và lượt S17 của TV4 với TV3. [Bằng chứng](eval/results/week3/summary.json) xác nhận hai lượt chạy riêng. Nhật ký không ghi danh tính người trực tiếp vận hành lượt TV4.

### 7.4. Kết quả đối chiếu và cách tái lập

| Giả thuyết | Kết quả test | Diễn giải |
|---|---|---|
| H1a | Biên nhãn đúng của F giảm 0,317 nat khi mất dấu, CI 95% [0,202, 0,437]. | Có bằng chứng ủng hộ H1a. |
| H1b | Spearman lần lượt −0,0384 và −0,0009 cho mất dấu và đảo ký tự. | Cả hai khoảng chứa 0. Chưa xác định được liên hệ thuận. |
| H2 | Chênh lệch mức giảm C trừ F lần lượt +2,02 và −0,33 điểm phần trăm. | Khoảng mất dấu chạm 0, khoảng đảo ký tự chứa 0. Chưa đủ bằng chứng. F chạy FP16 và các bản AWQ chạy BF16. |
| H3 | G = +0,05 điểm phần trăm, CI 95% [−0,91, +1,00]. Trên 711 câu chuẩn, S trừ R bằng −0,52 điểm phần trăm. | Chưa chứng minh được lợi thế của S hay sự tương đương giữa hai cách chọn. |

Ở seed 17, mất dấu có 25 câu chỉ R đúng và 25 câu chỉ S đúng. Với đảo ký tự, hai số là 21 và 34. Trong 105 cặp này, 53 cặp đã có cùng bên thắng trên câu chuẩn. Khi xét cả ba seed, bên thắng đảo chiều ở 17 cặp mất dấu và 33 cặp đảo ký tự. Vì vậy cần đọc [từng seed](eval/results/week3/rs_comparison.csv) cùng với G. CT08 cho chênh lệch cosine dương ở cả 18 phép đo dev. Chỉ số mô tả này chưa giải thích được độ chính xác trên test.

**Tái lập trên CPU.** Giải nén `dist/week3_handoff.zip` vào thư mục trống, giữ cả `.cache/`, rồi chạy lệnh sau trong môi trường Python của dự án. [Hướng dẫn](README.md#bàn-giao-kỹ-thuật-tuần-3) liệt kê đầu vào khi chạy từ repo.

```powershell
python -X utf8 scripts/close_week3.py --allow_test
```

Các gói riêng tư trong `dist/` gồm `tv1_week3_dev.zip` cho dev, `tv1_week3_handoff.zip` và `tv2_week3_handoff.zip` cho từng phần, `week3_handoff.zip` cho cả nhóm. Có nhãn test và dự đoán chi tiết trong gói chung. Giữ trọng số tại Output Kaggle tuần 2. Lần chạy F bị gián đoạn sau 672 câu chuẩn. [Log](data/tv3/week3/inference.csv) chỉ tính thời gian 39 câu cuối của lượt đó, đủ 711 dự đoán để tính điểm.

## 8. Tài liệu và khóa trích dẫn

Số trong ngoặc vuông dẫn đến danh mục dưới đây. Khóa cuối mỗi mục tương ứng với một bản ghi trong [tệp BibTeX](data/tv1/references.bib). TV1 đối chiếu vị trí công thức với đúng phiên bản tài liệu và chỉ trích dẫn các nguồn thực sự sử dụng.

1. **Kernighan và cs. (1990).** [A Spelling Correction Program Based on a Noisy Channel Model](https://aclanthology.org/C90-2036/). Tóm tắt và §1, PDF tr. 1. `kernighan1990`

2. **Nguyen và cs. (2018).** [A Fast and Accurate Vietnamese Word Segmenter](https://aclanthology.org/L18-1410/). §1, PDF tr. 1. `nguyen2018`

3. **Le-Hong (2021).** [Diacritics generation and application in hate speech detection on Vietnamese social networks](https://doi.org/10.1016/j.knosys.2021.107504). Phần mở đầu về khôi phục dấu tiếng Việt. `lehong2021`

4. **Ribeiro và cs. (2020).** [Beyond Accuracy: Behavioral Testing of NLP Models with CheckList](https://aclanthology.org/2020.acl-main.442/). §2.2, tr. 4904, INV và DIR. `ribeiro2020`

5. **Chai và cs. (2024).** [Tokenization Falling Short: On Subword Robustness in Large Language Models](https://aclanthology.org/2024.findings-emnlp.86/). §5, tr. 1587–1589, nhiễu ký tự và token. `chai2024`

6. **Bengio và cs. (2003).** [A Neural Probabilistic Language Model](https://www.jmlr.org/papers/volume3/bengio03a/bengio03a.pdf). Tr. 1138, 1141–1142, quy tắc chuỗi và log-likelihood trung bình. `bengio2003`

7. **Moore và Lewis (2010).** [Intelligent Selection of Language Model Training Data](https://aclanthology.org/P10-2041/). §2, tr. 221, so sánh hai mô hình ngôn ngữ. `moore2010`

8. **Fernandes và cs. (2021).** [Measuring and Increasing Context Usage in Context-Aware Machine Translation](https://aclanthology.org/2021.acl-long.505/). §3.1, tr. 6469 và Phụ lục A, CXMI. `fernandes2021`

9. **Kullback và Leibler (1951).** [On Information and Sufficiency](https://doi.org/10.1214/aoms/1177729694). Tr. 79–86, nguồn gốc đại lượng thông tin tương đối. `kullback1951`

10. **van Erven và Harremoës (2014).** [Rényi Divergence and Kullback-Leibler Divergence](https://arxiv.org/pdf/1206.2459). PDF tr. 6, định nghĩa ngay trước Định lý 5. `vanerven2014`

11. **Lin và cs. (2024).** [AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration](https://arxiv.org/html/2306.00978v6). MLSys 2024. Số phương trình theo bản arXiv v6, §3.2 (4)–(5) và §5.3. `lin2024`

12. **He và cs. (2025).** [Preserving LLM Capabilities through Calibration Data Curation: From Analysis to Optimization](https://proceedings.neurips.cc/paper_files/paper/2025/hash/54dcf25318f9de5a7a01f0a4125c541e-Abstract-Conference.html). Phần tóm tắt về tính đại diện và đa dạng của activation. `he2025`

13. **Bandarkar và cs. (2024).** [The Belebele Benchmark: a Parallel Reading Comprehension Dataset in 122 Language Variants](https://aclanthology.org/2024.acl-long.44/). §4.2 và Phụ lục A.4.2, tr. 767, chọn nhãn A–D. `bandarkar2024`

14. **Bartlett và cs. (2017).** [Spectrally-normalized margin bounds for neural networks](https://arxiv.org/pdf/1706.08498). Bản arXiv v2, §3.1 tr. 6 và Bổ đề A.3 tr. 13. `bartlett2017`

15. **Yang và cs. (2026).** [Target-Aware Calibration Data Selection for Preserving Uncertainty in Quantized Language Models](https://aclanthology.org/2026.findings-emnlp.670/). §3.2, Mệnh đề 1 tr. 14076 và §C.2, Mệnh đề 3 tr. 14089. `yang2026`

16. **Koehn (2004).** [Statistical Significance Tests for Machine Translation Evaluation](https://aclanthology.org/W04-3250/). §6, tr. 393–394, bootstrap ghép cặp. `koehn2004`

17. **Zar (2014).** [Spearman Rank Correlation: Overview](https://doi.org/10.1002/9781118445112.stat05964). Mục tổng quan về tương quan hạng và trường hợp đồng hạng. `zar2014`

18. **Nayak và Raghavan.** [CS276, Lecture 7: Scoring and Results Assembly](https://web.stanford.edu/class/cs276/handouts/lecture7-vectorspace-1per.pdf#page=5). Tài liệu giảng dạy, tr. 5, công thức cosine. `stanfordCosine`

**Tài liệu triển khai.** [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) · [Belebele](https://huggingface.co/datasets/facebook/belebele) · [Ví dụ AWQ trong LLM Compressor](https://docs.vllm.ai/projects/llm-compressor/en/stable/examples/awq/). Khi chạy, TV3 ghi lại phiên bản thực tế của mô hình và thư viện.

