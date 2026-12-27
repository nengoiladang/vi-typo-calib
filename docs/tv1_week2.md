# TV1 · Phương pháp và bàn giao tuần 2

**Ngày 8–14 theo [kế hoạch](../PLAN.md) · 27/12/2026 · [tv1-week2-v1](../configs/tv1_week2.json)**

> **Cập nhật sau bàn giao.** Các số về phiếu và dev bên dưới thuộc thời điểm TV1 bàn giao. [Bản TV2 đã phân xử](tv2_week2.md) có 352 cặp dev. [TV3](tv3_week2.md) đã chạy 9 checkpoint và CT08. [Bảng R/S đủ ba seed](../eval/results/current/rs_dev.json) khớp với [phân tích của TV4](tv4_week2.md). Giữ nguyên các giả thuyết, seed và lựa chọn lớp ban đầu.

**Đã xác nhận 9/9 manifest đủ ngân sách.** R và S dùng cùng phần chuẩn ở cả ba seed. Trong cả sáu cặp seed × loại lỗi, S có điểm nhạy trung bình cao hơn R. Mức tăng số token chỉ liên hệ yếu với điểm nhạy trên Wikipedia. Các kết quả này kiểm tra cách chọn mẫu. Để biết S có cải thiện đọc hiểu hay không, cần dự đoán từ các checkpoint chính.

| Ngày | Kết quả của TV1 | Điều kiện còn thiếu |
|---|---|---|
| 8 | Tái tạo từng manifest, đối chiếu token và log chạy thử bộ nạp của TV3, bắt đầu từ C17/R17/S17. | TV3 xác nhận từng checkpoint sau lượng tử hóa. |
| 9 | Khớp danh sách 100 cặp. TV1 có 100 quyết định, TV2 có 0. Đã chuẩn bị phép đối chiếu theo `pair_id`. | Lượt đọc độc lập, rà bất đồng và phân xử chung. |
| 10 | Kiểm tra nhóm 25%, độ dài, số lần sửa, cắt đuôi, giao ID. Soạn [5 nhóm câu](../data/tv1/behavioral.jsonl). | TV2 duyệt nhãn và ghép vào bộ 20 nhóm. |
| 11 | Tính TIR và Spearman trên 1.000 đoạn, tách riêng hai lỗi. | H1b dùng dữ liệu câu hỏi riêng. |
| 12 | Viết CT04–06, chọn lớp và dự toán CT08. | TV3 xác nhận thời gian còn lại trên GPU. |
| 13 | Đối chiếu mẫu R/S qua ba seed, viết nghiên cứu liên quan, chuẩn bị [bảng dev](../scripts/tv1_compare_dev.py). | Chưa có dự đoán dev đủ ngân sách của R/S. |
| 14 | Ghi phiên bản giả thuyết, phép đo và phân tích bổ sung trước test. | Chờ biên bản chung, gồm seed bootstrap do TV4 chốt. |

Dữ liệu vẫn ở trạng thái `frozen_candidate`. **Test vẫn khóa.** Không dùng bất kỳ dự đoán test nào trong báo cáo.

## 1. Bàn giao manifest cho TV2 và TV3

Gốc dữ liệu là lượt chấm [Kaggle tuần 1](week1_kaggle_results.md), có `score_run_id` và SHA-256 của `scores.jsonl` trong [cấu hình tuần 2](../configs/tv1_week2.json). Mô hình và tokenizer là `Qwen/Qwen2.5-1.5B-Instruct` tại `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`. F chấm ở FP16 với SDPA. [Cấu hình AWQ](../quant/config/awq_w4a16.json) dùng W4A16, BF16 khi tìm tỷ lệ, SDPA, nhóm 128, đối xứng, `duo_scaling=both`, bỏ qua `lm_head`.

Kiểm tra độc lập trên CPU gồm ba bước.

1. Ghép `id` với [kho TV2](../data/tv2/candidates.jsonl), kiểm nguồn, mã tài liệu, tập `calibration`, danh sách loại, hash và thông tin tạo lỗi bằng seed 17. Dùng bản tokenizer đi kèm checkpoint tuần 1 sau khi kiểm SHA-256 để mã hóa lại. Khớp 3.000/3.000 chuỗi cùng 64 token đích cho mỗi ID. Điểm và token đưa vào AWQ lấy từ lượt chấm đầy đủ.
2. Tái tạo bằng [bộ chọn](../vi_typo_calib/selection.py), so toàn bộ nội dung với từng manifest, gồm thứ tự, ID, nguồn, seed, điểm, nhóm 25%, hạn ngạch, token và phần đuôi đã cắt. Đối chiếu riêng toàn bộ mục chuẩn của R và S theo thứ tự.
3. Nạp bằng [bộ chuyển đổi của TV3](../quant/manifest_adapter.py), so từng `input_ids` và mặt nạ với mục tương ứng, đối chiếu cấu hình, hash và thống kê với `manifest_dry_run/`. Mỗi chuỗi dài 177–457 token sau cắt. Cả 1.437 lượt chuỗi đều giữ trọn phần đầu và ít nhất một token đích. Log `dry_run` xác nhận đầu vào của bộ nạp. TV3 vẫn phải kiểm log thực chạy, nạp lại và chấm dev.

Mỗi C dùng 65.536 token chuẩn. Mỗi R và S dùng 32.768 token chuẩn, 16.384 token mất dấu và 16.384 token đảo ký tự. Bảng ghi số **chuỗi** và 12 ký tự đầu của `manifest_sha256`. Mã đầy đủ và SHA-256 theo byte của tệp nằm trong `handoff.json`.

| Bản | Chuẩn | Mất dấu | Đảo | Tổng chuỗi | ID gốc khác nhau | Mã manifest |
|---|---:|---:|---:|---:|---:|---|
| C17 | 160 | 0 | 0 | 160 | 160 | `db9274a767c9` |
| R17 | 79 | 39 | 41 | 159 | 152 | `2f716fe0d5ca` |
| S17 | 79 | 40 | 40 | 159 | 152 | `99644b61e242` |
| C42 | 158 | 0 | 0 | 158 | 158 | `4e3cde88a03b` |
| R42 | 80 | 39 | 40 | 159 | 153 | `08e5c2af70b1` |
| S42 | 80 | 41 | 40 | 161 | 153 | `4b73906c5693` |
| C2026 | 159 | 0 | 0 | 159 | 159 | `09d86ea0e5a2` |
| R2026 | 81 | 39 | 40 | 160 | 146 | `956b2f9b2954` |
| S2026 | 81 | 42 | 39 | 162 | 156 | `f73dcbdcff61` |

TV3 dùng trực tiếp `entries[].token_ids` theo thứ tự tệp. Bỏ padding khi đếm ngân sách. Tránh giải mã rồi mã hóa lại vì ranh giới ghép phần đầu và đích có thể đổi. Dùng thư mục mới cho lượt chính, tách khỏi `quant_trial`. Theo mục 6 của kế hoạch, chỉ mở rộng sau khi ba bản seed 17 nạp được, cho điểm hữu hạn và qua kiểm tra dev.

## 2. Chọn mẫu và độ nhạy trên kho Wikipedia

### Nhóm 25% và TIR

Xếp theo điểm giảm dần trong `viwiki`, hòa điểm thì dùng ID tăng dần, chọn riêng 250 ứng viên mỗi lỗi. Hai nhóm có 90 ID gốc chung. Hạng 250 và 251 lần lượt đạt 0,055673 và 0,055574 khi mất dấu, 0,015336 và 0,015321 khi đảo. Các ngưỡng này phát sinh từ thứ hạng trên kho đã đóng phiên bản.

Với $N$ là số token phần đầu, $r_T=(N(T(x))-N(x))/N(x)$. Dùng đúng `prefix_lengths` đã kiểm, loại toàn bộ 64 token đích và padding. Mỗi hàng dưới có 1.000 quan sát. Spearman là tương quan Pearson giữa hai dãy hạng trung bình khi đồng hạng. Nếu một biến hằng thì kết quả không xác định. Điểm nhạy tính theo nat/token.

| Lỗi | TIR trung bình | TIR trung vị | Giảm / bằng / tăng số token | Điểm TB | Số điểm dương | Spearman TIR với điểm |
|---|---:|---:|---:|---:|---:|---:|
| Mất dấu | 1,781% | 1,778% | 16 / 11 / 973 | 0,033332 | 758 | 0,07810 |
| Đảo ký tự | 1,885% | 1,842% | 1 / 4 / 995 | 0,006581 | 613 | 0,07932 |

Các trường hợp TIR bằng 0 đều thay đổi ID token. Đã đối chiếu hai hệ số bằng `scipy.stats.spearmanr`. Hai liên hệ dương yếu cho thấy mức tăng số token riêng lẻ ít phản ánh thứ hạng điểm nhạy trong kho này. **H1b** xét TIR của riêng câu hỏi và thay đổi biên nhãn đúng trên Belebele. Hai phép tính có đơn vị quan sát khác nhau.

Tính gộp theo số vị trí đủ điều kiện, mất dấu sửa 16.556/164.965 vị trí (10,036%), đảo sửa 4.029/79.897 (5,043%). Bảng dưới lấy trung bình theo đoạn để so nhóm 25% với toàn kho.

| Lỗi | Nhóm | Token phần đầu sau sửa | Lần sửa | TIR | Điểm nhạy |
|---|---|---:|---:|---:|---:|
| Mất dấu | Toàn kho | 355,20 | 16,56 | 1,781% | 0,03333 |
| Mất dấu | 25% cao nhất | 347,81 | 17,42 | 1,872% | 0,09902 |
| Đảo ký tự | Toàn kho | 355,55 | 4,03 | 1,885% | 0,00658 |
| Đảo ký tự | 25% cao nhất | 353,61 | 4,36 | 2,053% | 0,03599 |

### Đối chiếu R và S qua ba seed

Mỗi ô có dạng **R / S**. Các cột từ phần đầu đến điểm là trung bình theo chuỗi của đúng loại lỗi. Cột cuối đếm số chuỗi bị rút phần tiếp nối để khớp hạn ngạch. Mọi điểm nhạy đều tính trước cắt.

| Lỗi | Seed | Trong nhóm 25% | Token phần đầu | Token đích giữ lại | Lần sửa | Điểm nhạy | Chuỗi bị cắt |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mất dấu | 17 | 9 / 40 | 360,10 / 355,23 | 60,00 / 54,38 | 17,72 / 17,75 | 0,03091 / 0,10085 | 3 / 7 |
| Mất dấu | 42 | 12 / 41 | 363,31 / 336,27 | 56,79 / 63,34 | 17,10 / 17,54 | 0,03207 / 0,10006 | 5 / 1 |
| Mất dấu | 2026 | 10 / 42 | 361,05 / 329,43 | 59,05 / 60,67 | 17,03 / 16,86 | 0,03026 / 0,09858 | 4 / 3 |
| Đảo | 17 | 9 / 40 | 341,68 / 354,35 | 57,93 / 55,25 | 3,93 / 4,40 | 0,00369 / 0,03348 | 4 / 6 |
| Đảo | 42 | 12 / 40 | 345,60 / 355,08 | 64,00 / 54,53 | 4,03 / 4,15 | 0,00502 / 0,03533 | 0 / 7 |
| Đảo | 2026 | 15 / 39 | 354,50 / 357,79 | 55,10 / 62,31 | 4,15 / 4,46 | 0,01457 / 0,02971 | 6 / 2 |

Cùng seed, R và S có 79/80/81 ID chuẩn chung theo thứ tự 17/42/2026. Phần mất dấu trùng 2/4/2 ID và phần đảo trùng 2/2/2 ID. Khi so **khác seed** trong cùng phương pháp, bảng ghi kích thước giao của các tập ID theo từng điều kiện. Một ID có thể xuất hiện ở nhiều điều kiện. Mỗi cặp `(id, variant)` chỉ xuất hiện một lần trong một manifest.

| Điều kiện | 17 với 42 | 17 với 2026 | 42 với 2026 |
|---|---:|---:|---:|
| C chuẩn | 31 | 21 | 27 |
| Phần chuẩn chung của R và S | 8 | 7 | 9 |
| R mất dấu | 1 | 4 | 0 |
| S mất dấu | 3 | 5 | 6 |
| R đảo | 5 | 1 | 3 |
| S đảo | 6 | 6 | 4 |

**Điểm cần theo dõi khi diễn giải.** Ở cả ba seed, phần đầu mất dấu của S ngắn hơn R, còn phần đầu đảo của S dài hơn và có nhiều lần sửa hơn. Với đảo ký tự ở seed 42, R giữ đủ 64 token đích trung bình, S giữ 54,53. Cố định ngân sách token vẫn để lại chênh lệch về số đoạn, độ dài, mật độ lỗi và lượng văn bản tiếp nối. S lấy từ tập nhỏ hơn nên có thể lặp ID giữa seed nhiều hơn. Giữ nguyên ngưỡng, báo các chênh lệch này cùng kết quả H3.

## 3. Đối chiếu kiểm nghĩa và bộ câu bổ sung

**Đọc độc lập.** Mẫu 100 cặp có 50 cặp mỗi lỗi, gồm 17 cặp dev và 83 cặp test phục vụ kiểm nghĩa. [Phiếu 1](../data/tv2/review_tv1.csv) do Codex AI đọc. [Phiếu 2](../data/tv2/review_tv2.csv) còn trống tại thời điểm bàn giao. Tỷ lệ trùng quyết định và danh sách bất đồng hiện là `null`. Mẫu này chưa cho phép suy rộng độ tin cậy của nhãn trên toàn bộ dữ liệu.

Sau khi TV2 điền đủ người đọc, ngày, lý do và quyết định, chạy lệnh `--reviews-only` ở mục 7. [Mã đối chiếu](../vi_typo_calib/review.py) kiểm cùng 100 cặp nguồn, hai danh tính khác nhau và loại bản sao nguyên quyết định kèm lý do. Các kiểm tra tự động chỉ phát hiện một số lỗi nhập liệu. TV2 cần xác nhận đã đọc độc lập trước khi xem phiếu 1.

- So đúng ba mức `keep`, `revise`, `exclude` trong `decision` theo `pair_id` trước phân xử. Tỷ lệ trùng là số quyết định giống nhau chia cho 100 hoặc 50 theo từng lỗi. Xem hai lý do cạnh nhau trong `review.json` ở các cặp bất đồng.
- TV1 và TV2 xét câu gốc, nhãn, phương án và ảnh hưởng của vị trí sửa. Giữ nguyên hai quyết định, ghi kết luận chung vào `adjudication` của cả hai phiếu. Nếu sửa văn bản, tạo phiên bản mới và đọc lại. Ghi lý do giải quyết từng bất đồng và phạm vi loại vào [nhật ký](../data/tv2/adjudication.json) theo [quy trình khóa](week1_review.md).
- Chỉ TV2 chốt bản dữ liệu sau khi đủ bằng chứng. TV4 đồng bộ dev, phiên bản và mẫu số. Việc đóng băng dữ liệu không tự bật chấm test.

**Năm nhóm ngoài Belebele.** [Tệp JSONL cho TV2](../data/tv1/behavioral.jsonl) có một đoạn và bốn lựa chọn chung mỗi nhóm. Dùng `group_id` làm ID tạo lỗi với seed 17. Câu `clean`, `strip_diacritics` và `swap_adjacent` dùng `answer`. Câu `directional` dùng `directional_answer`. Trường `rationale` dành cho người duyệt, giữ ngoài prompt.

| Nhóm | Thay đổi có chủ đích | Nhãn chuẩn và hai lỗi | Nhãn đổi nghĩa |
|---|---|---|---|
| `tv1-01` | Tàu cao tốc → tàu du lịch | A · Bến Bắc | C · Bến Tây |
| `tv1-02` | Nhiều nhất → ít nhất | B · Tổ Hai | D · Tổ Một |
| `tv1-03` | Sau → trước khi sửa mái | C · Phòng 3 | B · Phòng 4 |
| `tv1-04` | Có mưa → khô ráo | D · Nhà thi đấu | B · Sân cỏ |
| `tv1-05` | Người trao hộp xanh là bác bảo vệ → Lan | A · Lan | D · Hoa |

Hai mươi đầu vào có 6 nhãn A, 5 B, 4 C, 5 D. TV2 rà lại khi ghép đủ 20 nhóm. Dựa theo [Ribeiro và cs., §2.2, tr. 4904](https://aclanthology.org/2020.acl-main.442.pdf#page=3), nhóm dùng kiểm thử bất biến (INV) và có hướng (DIR). Với F, C17, R17, S17, báo riêng tỷ lệ nhóm mà cả câu chuẩn và câu đối chiếu đều đúng cho từng lỗi và DIR. Hai dự đoán giống nhau nhưng đều sai vẫn trượt INV. Loại toàn bộ đầu vào phụ khỏi $G$.

## 4. CT04–06 và nghiên cứu liên quan

### CT04 · Xác suất phần tiếp nối

[Bengio và cs. (2003), tr. 1138, 1141–1142](https://www.jmlr.org/papers/volume3/bengio03a/bengio03a.pdf#page=2) phân rã xác suất chuỗi theo các xác suất có điều kiện và sử dụng log-likelihood trung bình. Áp dụng cho mô hình F đã đóng băng với phần đầu $x$ và dãy đích quan sát $t=(t_1,\ldots,t_L)$, nhóm tính

$$
P_F(t\mid x)=\prod_{i=1}^L P_F(t_i\mid x,t_{<i}),\qquad
\ell_F(t\mid x)=-\frac1L\sum_{i=1}^L\log P_F(t_i\mid x,t_{<i}).
$$

Dùng văn bản thô, log tự nhiên và NLL FP32, đơn vị nat/token. [Bước chuẩn bị](../vi_typo_calib/data.py) tách $t$ một lần và ghép cùng $L=64$ ID sau từng phần đầu được mã hóa riêng, không thêm token đặc biệt. Giới hạn 512 token trên toàn chuỗi. [Bộ chấm](../vi_typo_calib/scoring.py) che nhãn phần đầu và padding, vẫn cho attention vào phần đầu. Sau dịch nhãn một vị trí, logit cuối phần đầu dự đoán $t_1$. Chỉ khi ghép đủ ngân sách AWQ mới cắt đuôi. AWQ sử dụng cả phần đầu và phần đích giữ lại.

### CT05 · Chọn theo chênh lệch NLL

Nhóm định nghĩa độ nhạy riêng cho từng lỗi $T$. Với cùng đích và cùng độ dài, thay CT04 vào hiệu rồi gộp logarit cho

$$
s_T(x,t)=\ell_F(t\mid T(x))-\ell_F(t\mid x)
=\frac{\log P_F(t\mid x)-\log P_F(t\mid T(x))}{L}
=\frac1L\log\frac{P_F(t\mid x)}{P_F(t\mid T(x))}.
$$

Nếu NLL tăng từ 1,8 lên 2,1 thì $s_T=+0,3$ nat/token. Điểm âm cho biết phần đích quan sát được F gán xác suất cao hơn khi ngữ cảnh có lỗi. Giữ nguyên dấu khi xếp hạng. S lấy ngẫu nhiên không hoàn lại trong nhóm 25% mỗi lỗi. R lấy ngẫu nhiên từ toàn kho. Các biến thể đã chấm giữ nguyên giữa seed. Chi phí chấm thêm trên T4 là 344,31 giây cho cả kho, bước tạo cả chín manifest mất 0,60 giây. Đây là chi phí một lần dùng chung.

### CT06 · Phân biệt điểm quan sát với KL

Cố định $x,T(x)$ và $L$. Gọi $P$ và $Q$ là hai phân phối trên **toàn bộ** chuỗi đích dài $L$ do F sinh lần lượt theo $x$ và $T(x)$. Theo [van Erven và Harremoës, tr. 6, định nghĩa trước Định lý 5](https://arxiv.org/pdf/1206.2459#page=6), khi lấy kỳ vọng theo chính $P$, ta suy ra

$$
\mathbb E_{t\sim P}[s_T]=\frac1L\sum_t P(t)\log\frac{P(t)}{Q(t)}
=\frac{D_{\mathrm{KL}}(P\|Q)}{L}.
$$

Ở đây tác giả Wikipedia viết phần tiếp nối và mỗi đoạn cung cấp một đích. Trung bình quan sát trên nhiều ngữ cảnh là chênh NLL thực nghiệm. Điều kiện lấy mẫu từ $P$ chưa được bảo đảm, nên không diễn giải điểm của một đoạn hay trung bình kho là KL. Điểm từng đoạn có thể âm.

### Đối chiếu và giới hạn tính mới

| Nguồn | Liên hệ và ranh giới của phép so sánh |
|---|---|
| [Moore và Lewis (2010), §2 tr. 221](https://aclanthology.org/P10-2041.pdf#page=2) | Chọn câu bằng chênh lệch cross-entropy của hai mô hình khác miền. CT05 giữ một mô hình và thay phần đầu bằng biến thể có lỗi. |
| [Fernandes và cs. (2021), §3.1 tr. 6469](https://aclanthology.org/2021.acl-long.505.pdf#page=3) | CXMI so xác suất của cùng bản dịch có và thiếu ngữ cảnh, cho phép dùng chung mô hình. CT05 đo thay đổi trên đích tiếng Việt khi làm nhiễu ngữ cảnh để tuyển mẫu hiệu chuẩn. |
| [Chai và cs. (2024), §5](https://aclanthology.org/2024.findings-emnlp.86.pdf#page=6) | Nghiên cứu biến đổi ở cấp ký tự và token. TIR trong mục 2 là cách đo nhóm chọn để mô tả sự thay đổi độ dài. |
| [Lin và cs. (2024), AWQ bản v6, §3.2 (4)–(5) và §5.3](https://arxiv.org/html/2306.00978v6) | AWQ tìm tỷ lệ theo kênh để hạn chế sai lệch đầu ra của lớp. Ở thí nghiệm đổi nguồn trên OPT-6.7B INT3, độ nhạy của AWQ tương đối thấp. Cần đo riêng trên Qwen W4A16. Tín hiệu dự đoán cuối ở CT05 chưa bảo đảm giảm sai số lớp ở CT07. |
| [He và cs. (2025), tóm tắt](https://proceedings.neurips.cc/paper_files/paper/2025/hash/54dcf25318f9de5a7a01f0a4125c541e-Abstract-Conference.html) và [COLA, §4](https://arxiv.org/html/2510.10618v1) | Xét tính đại diện và đa dạng trong không gian activation. CT08 chỉ đo hướng của vector trị tuyệt đối trung bình, chưa đo độ phủ hay độ đa dạng. |
| [Yang và cs. (2026), Algorithm 1 tr. 14076](https://aclanthology.org/2026.findings-emnlp.670.pdf#page=4) | DPQ phối hợp mẫu có khoảng cách xác suất hai đáp án đầu nhỏ và mẫu neo cho GPTQ. S chọn theo thay đổi NLL của phần tiếp nối, với đối chứng R trên AWQ. |

Đóng góp có thể kiểm chứng là so sánh có đối chứng trong bối cảnh lỗi gõ tiếng Việt, cùng quy trình nối từng điểm về đúng token hiệu chuẩn. Hiệu log-xác suất, chọn mẫu theo mô hình gốc và phối hợp với dữ liệu chung đều có tiền lệ. Thiết kế này chưa so trực tiếp với COLA hoặc DPQ, chưa đánh giá bảo toàn bất định và chưa đủ cơ sở tuyên bố ưu thế trên mô hình, miền hay kiểu lỗi khác.

## 5. CT08 · Lớp và dự toán gửi TV3

**Đề xuất trước khi đo.** Dùng F ở FP16, `eval()`, tắt cache. Chỉ số lớp bắt đầu từ 0. Chọn **0, 14, 27** trong 28 lớp theo cấu hình đã lưu để phủ đầu, giữa và cuối. Gắn `forward_pre_hook` ở `model.layers.{layer}.self_attn.q_proj`. Kiểm tra bề rộng đầu vào 1.536 kênh. Thu cả ba lớp trong cùng lượt truyền.

- Với từng R/S, dùng mọi token hợp lệ trong manifest sau cắt, gồm cả phần chuẩn. Với mỗi lỗi dev, chạy prompt đầy đủ [của TV4](../eval/config/eval.yaml), dùng offset trên chính prompt để chỉ giữ token giao với khoảng ký tự của trường câu hỏi. Loại padding và token đặc biệt, kiểm tra thủ công ranh giới và phép dịch do padding trái trong lượt thử.
- Cộng $\lvert h_{ij}^{(l)}\rvert$ theo kênh bằng FP32, chia cho tổng số vị trí giữ lại $n_D$. Mỗi token có cùng trọng số. Lưu số token, vector $a_D^{(l)}$, mã manifest hoặc mã phiên bản dev, thời gian và đỉnh VRAM. Dùng lại vector dev cho các seed trên cùng phiên bản.
- Tính $\Delta_{\cos}=\cos(a_S^{(l)},a_{\mathrm{dev},T}^{(l)})-\cos(a_R^{(l)},a_{\mathrm{dev},T}^{(l)})$ theo từng lớp, lỗi và seed. Nếu một chuẩn bằng 0, ghi không xác định. Báo cả hai cosine gốc. Miền văn bản, độ dài và định dạng prompt khác nhau nên kết quả chỉ mô tả mức tương đồng theo cách gộp này.

**Ước lượng có điều kiện.** Từ `scoring/full`, 344,31 giây cho 1.251.818 token của toàn bộ 3.000 chuỗi trên T4. Từ hai bảng `fp16__seed-0__*__dev.csv` nhiễu sau lọc, tổng `n_prompt_tokens` là 52.609 + 52.305 token cho 179 + 177 prompt. Dùng độ dài cả prompt để dự toán chi phí truyền qua mô hình. Chỉ tính vị trí câu hỏi khi cộng activation.

Với $k$ cặp seed, khối lượng $N=2k\times65\,536+104\,914$. Giả sử một phiên có sẵn trọng số trên đĩa, dành 60 giây chuẩn bị và xét hai kịch bản tốc độ tính theo thời gian mỗi token bằng 1 hoặc 2 lần lượt chấm kho. Số phút dự kiến bằng $1{,}25(60+cN\times344{,}31/1\,251\,818)/60$ với $c\in\{1,2\}$.

| Phạm vi | Chuỗi hiệu chuẩn | Prompt dev | Token truyền qua F | Số hiệu cosine | Phút kể cả 25% dự phòng |
|---|---:|---:|---:|---:|---:|
| R17 và S17 | 318 | 356 | 235.986 | 6 | 2,6–4,0 |
| Cả ba cặp R/S | 960 | 356 | 498.130 | 18 | 4,1–7,0 |

Hai hàng là các phương án thay thế. Khi cộng vào dự toán chung đã có hệ số dự phòng, dùng chi phí gốc trước hệ số 1,25. Thời gian thực còn phụ thuộc padding, hook và tốc độ nạp. TV3 có thể đo trước 32 chuỗi, chia đều cho R17, S17 và hai lỗi dev, rồi cập nhật dự toán và kiểm mặt nạ. Ưu tiên chín lượt chính và đánh giá. **Chưa chạy CT08** vì chưa có xác nhận quota còn dư.

## 6. Biên bản phương pháp của TV1 trước test

Ký hiệu $I_T$ là các ID có cả câu chuẩn và biến thể $T$ hợp lệ. Tính độ chính xác nhiễu $A_M^T$, độ chính xác chuẩn đi kèm $A_M^{0,T}$ trên cùng $I_T$ cho mọi cấu hình và seed. Mức giảm là $D_M^T=A_M^{0,T}-A_M^T$. Báo thêm độ chính xác trên toàn bộ câu chuẩn. Nếu thiếu dự đoán thì chạy bù, giữ nguyên mẫu số đã khóa. Khi đối chiếu hai lỗi trực tiếp, dùng giao ba điều kiện.

| RQ | Giả thuyết có hướng | Phép đo đã chọn |
|---|---|---|
| RQ1 · Phản ứng của F | H1a. Mất dấu làm giảm biên nhãn đúng trung bình. | $m_F=z_y-\max_{j\ne y}z_j$ từ điểm log-xác suất A–D. Trung bình $\Delta m^T=m_F(q)-m_F(T(q))>0$ cho mất dấu. Đảo là bổ sung. |
| RQ1 · Thay đổi tách token | H1b. TIR tăng đi cùng mức giảm biên lớn hơn. | $\rho_s(r_T(q),\Delta m^T)>0$ riêng từng lỗi. Chỉ đếm token của câu hỏi, không thêm token đặc biệt. |
| RQ2 · Lượng tử hóa | H2. Mức giảm ở C lớn hơn ở F. | Trung bình theo seed của $D_C^T-D_F^T>0$ riêng từng lỗi. Báo thêm $D_C^T-D_R^T$, khoảng cách với F và khác biệt số học FP16/BF16. |
| RQ3 · Chọn mẫu | H3. S có độ chính xác nhiễu trung bình cao hơn R. | Chỉ số chính duy nhất là $G>0$ như dưới đây. |

$$
G_{T,b}=A_{S,b}^T-A_{R,b}^T,\qquad
G=\frac13\sum_{b\in\{17,42,2026\}}\frac{G_{\mathrm{mất\ dấu},b}+G_{\mathrm{đảo},b}}2.
$$

Đối chiếu $B_{T,b}=D_{R,b}^T-D_{S,b}^T=G_{T,b}-(A_{S,b}^{0,T}-A_{R,b}^{0,T})$. Nếu S cải thiện trên câu chuẩn nhiều hơn trên câu nhiễu thì $G_T$ có thể dương trong khi $B_T$ âm. Tách số câu chỉ S đúng, chỉ R đúng và các loại đổi đáp án từ chuẩn sang nhiễu. Báo từng seed, trung bình, độ lệch chuẩn mẫu, chênh lệch tỷ lệ nhân 100 thành điểm phần trăm. Các phân tích theo độ dài, điểm nhạy, TIR, biên F, chi phí, INV/DIR và CT08 có vai trò bổ trợ.

TV4 dùng 5.000 lần bootstrap ghép cặp theo `passage_id`. Rút có hoàn lại đúng số đoạn, giữ số lần lặp cùng mọi câu, điều kiện, cấu hình và seed. Tính lại mẫu số theo lỗi, thứ hạng, các hiệu và $G$ trong từng lần. Báo số lần không xác định do biến hằng. Dùng phân vị 2,5% và 97,5%. Khoảng 95% của $G$ hoàn toàn dương ủng hộ H3, hoàn toàn âm đi ngược H3, chứa 0 thì chưa xác định chiều. Khoảng này phản ánh bất định theo đoạn với các seed đã chạy.

**Lịch sử thay đổi**

- **15/12/2026** · [Tuần 1](tv1_week1.md) đặt ba câu hỏi về chênh lệch với F, trộn lỗi và chọn theo độ nhạy. Đã xem kết quả dev F và S17 thử. [Sau lọc](week1_review.md), khi đảo ký tự, 6 câu F chuyển đúng → sai và 7 câu sai → đúng dù chỉ tăng ròng một câu đúng.
- **27/12/2026** · `tv1-week2-v1`, trên mã nền `bf65290` và bản `PLAN.md` hiện có. Sau khi xem dev và trước test, bổ sung H1a/H1b và phân tích biên, quy về RQ2–3 các so sánh cũ, cố định cách gộp $G$ và đối chiếu $B_T$. Giữ nguyên kho, biến thể, seed, tỷ lệ, ngưỡng 25% và ngân sách. Ghi trước lớp CT08 và 5 nhóm câu phụ. Chưa có kết quả dev R/S chính để điều chỉnh theo.
- **Cập nhật ngày 28/12/2026** · [TV4 đã chốt phần kỹ thuật](../eval/qa/day14_protocol_freeze.md) gồm quy tắc hòa và seed bootstrap 2026 cho 5.000 lần lấy mẫu. Giữ nguyên tệp cấu hình TV1 ban đầu để bảo toàn mã kiểm tra. [Phần nhóm còn xác nhận](../eval/qa/day14_team_decision.md) gồm tính độc lập của phiếu, giao thức, phạm vi bộ phụ, quota và người vận hành. Giữ `allow_test_eval: false`.

## 7. Tái lập và đầu ra

Từ thư mục gốc, dùng môi trường Python của dự án với [phụ thuộc CPU](../requirements-kaggle.txt). Giải nén `week1_acceptance_outputs.zip` vào `outputs/week1/` sao cho có `scoring/full`, `selections`, `manifest_dry_run` và `quant_trial`. Không cần GPU, tải mô hình hay truy cập mạng.

```bash
python scripts/tv1_week2.py --bundle dist/tv1_week2.zip
python -m unittest discover -s tests -p test_tv1_week2.py -v
```

[Bộ kiểm tra](../scripts/tv1_week2.py) và [phép thống kê](../vi_typo_calib/selection_analysis.py) tạo các tệp dưới `outputs/week2/tv1/`. Dùng `--run-root` hoặc `--output` để thay đường dẫn. Số liệu trong CSV giữ đơn vị tỷ lệ, các bảng phía trên đã làm tròn.

| Tệp | Nội dung |
|---|---|
| `handoff.json` | Mã giao thức, mã lượt chấm, số chuỗi, số ID khác nhau, ngân sách, mã băm của chín manifest, phân bố nhãn phụ. |
| `candidates.csv` | 2.000 hàng theo ID và lỗi, độ dài phần đầu, hạng, TIR, điểm, số vị trí đủ điều kiện và số lần sửa. |
| `pool.csv` | Toàn kho và nhóm 25% của từng lỗi. Spearman chỉ tính trên toàn kho. |
| `selections.csv` | 21 hàng theo bản và điều kiện có dữ liệu, thống kê trước và sau cắt, độ dài, mật độ sửa, điểm và TIR. |
| `overlap.csv` | 30 phép so ID cùng điều kiện, gồm giao, hợp và Jaccard bằng kích thước giao chia kích thước hợp. |
| `review.json` | Trạng thái hai phiếu. Sau khi hoàn tất có tỷ lệ trùng quyết định và hai lý do ở từng bất đồng. |

Gói `dist/tv1_week2.zip` dành cho TV2/TV3 chứa bảng điểm JSONL, metadata, 9 manifest nguyên bản, báo cáo chọn mẫu, 5 nhóm câu và cấu hình. Không đóng gói phiếu, bảng dự đoán, dữ liệu Belebele hay trọng số. Mở cùng kho mã nguồn để tra các liên kết nội bộ. Mã `digest` dùng JSON chuẩn hóa trong [data.py](../vi_typo_calib/data.py), còn `file_sha256` tính trên byte tệp.

Chỉ đối chiếu phiếu, không cần kết quả Kaggle, bằng `python scripts/tv1_week2.py --reviews-only`. Lệnh chỉ ghi báo cáo, giữ nguyên từng phiếu và trạng thái dữ liệu.

Sau khi TV4 có đủ 18 lượt dev của 6 checkpoint R/S chính trên cùng bản Parquet, chạy lệnh sau với thư mục `per_item` tương ứng.

```bash
python scripts/tv1_compare_dev.py --dev-dir outputs/week2/eval/per_item
```

Lệnh kiểm tra QA của TV4, phiên bản dữ liệu, mã checkpoint, nhãn, prompt và tập ID. Kết quả `rs_dev.json` chứa $G_T$, $B_T$, số câu chỉ từng bên đúng, $G$ mỗi seed và độ lệch chuẩn mẫu của $G$. Lệnh dừng khi thiếu dữ liệu, gặp bản thử hoặc có sai khác. **Chưa có bảng điểm dev R/S chính** tại thời điểm bàn giao.
