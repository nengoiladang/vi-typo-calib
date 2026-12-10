# TV1 — Bàn giao tuần 1

Ngày cập nhật: **10/12/2026**. Phạm vi theo `PLAN.md`; môi trường chạy dữ liệu thật: **Kaggle**, theo lựa chọn của người dùng. Xem [kiểm tra sau merge](week1_audit.md) và [notebook nghiệm thu chung](../notebooks/week1_acceptance_kaggle.ipynb).

## Trạng thái và giới hạn nghiệm thu

| Đầu việc | Bàn giao | Trạng thái |
| --- | --- | --- |
| Ngày 1–2: đọc tài liệu, ba câu hỏi nghiên cứu | Câu hỏi, bảng đối chiếu và phương pháp bên dưới | Đã viết, có nguồn gốc chính thức |
| Ngày 3–5: điểm nhạy, cùng continuation, kiểm tra mask | `vi_typo_calib/scoring.py`, bộ kiểm tra và 20 đoạn minh họa | Đã triển khai; kết quả chạy thật ghi trong `docs/verification.md` |
| Ngày 6–7: chấm kho ứng viên | CLI `score`, bảng CSV/JSONL, lưu tiến độ theo ID, notebook Kaggle | **TV2 đã có 1.000 đoạn; chưa có bảng điểm Qwen thật trong repo** |
| Ngày 6–7: chọn mẫu theo seed | Ba phương pháp × seed 17/42/2026 | Đã triển khai; kiểm tra ngân sách 65.536 token bằng fixture và chạy minh họa nhỏ |
| Kiểm tra ý nghĩa cùng TV2 | `data/tv2/review_tv1.csv`, `review_tv2.csv` | Đã có 100 cặp, mỗi loại 50; cả hai phiếu chưa được điền |

Các điểm trong `examples/smoke_results/` do mô hình nhỏ **khởi tạo ngẫu nhiên**, tokenizer ký tự và 20 đoạn tự soạn tạo ra. Chúng chỉ chứng minh đường đi của chương trình; không phải điểm của Qwen, không phải kho Wikipedia, không dùng cho lượng tử hóa chính và không cho phép kết luận chất lượng. Thư mục này không cung cấp accuracy, checkpoint AWQ hay chi phí GPU thật. Kết quả FP16 lịch sử của TV4 và giới hạn truy vết được ghi trong [báo cáo sau merge](week1_audit.md).

## Động cơ và ba câu hỏi nghiên cứu

Văn bản tiếng Việt người dùng nhập có thể thiếu dấu hoặc đảo ký tự. Nếu dữ liệu hiệu chuẩn chỉ chứa câu chuẩn, những ngữ cảnh có lỗi có thể được biểu diễn chưa đủ trong quá trình lượng tử hóa. Đây là động cơ để kiểm tra một cách chọn mẫu dựa trên phản ứng của mô hình gốc, chưa phải bằng chứng rằng cách đó tốt hơn.

1. **RQ1 — Mức suy giảm:** AWQ W4A16 làm thay đổi accuracy đọc hiểu tiếng Việt bao nhiêu so với FP16, riêng trên đầu vào chuẩn, bỏ dấu và đảo ký tự? Báo cáo `Acc_AWQ − Acc_FP16` cho từng điều kiện, lấy cùng câu và cùng biến thể.
2. **RQ2 — Vai trò của dữ liệu có lỗi:** Hỗn hợp ngẫu nhiên 50/25/25 có bảo toàn accuracy trên câu có lỗi tốt hơn hiệu chuẩn hoàn toàn bằng văn bản chuẩn, và có đánh đổi accuracy trên câu chuẩn không? Giữ mô hình, ngân sách, seed và cấu hình AWQ cố định.
3. **RQ3 — Giá trị của tiêu chí chọn mẫu:** Khi tỷ lệ, phần chuẩn và hạn ngạch nguồn/chủ đề giống nhau, chọn lỗi từ nhóm điểm nhạy cao nhất có tốt hơn hỗn hợp ngẫu nhiên không, với chi phí chấm điểm bao nhiêu? Phép so sánh chính là `Acc_mixed_sensitive − Acc_mixed_random`; báo cả kết quả âm và độ dao động qua ba seed.

TV4 phụ trách accuracy và bootstrap theo cụm đoạn văn trên các cặp câu; TV1 không suy diễn accuracy từ điểm nhạy. Ba seed là mô tả dao động, không bảo đảm kết quả khái quát. Không dùng nhãn, dự đoán hay độ khó của test để chọn dữ liệu hoặc sửa ngưỡng.

## Đối chiếu nghiên cứu liên quan

Đã đối chiếu nguồn chính thức ngày 01/12/2026. Mô tả dưới đây là diễn giải; không sao chép kết quả định lượng từ bài sang thí nghiệm này.

| Công trình | Cơ chế và mục tiêu trong nguồn | Liên hệ với thiết kế này | Khác biệt và điều chưa được chứng minh |
| --- | --- | --- | --- |
| **Lin và cộng sự, AWQ, MLSys 2024** | Dùng thống kê activation để nhận diện kênh trọng số quan trọng; scale tương đương giúp giảm sai số lượng tử hóa trọng số. Đọc §3 và §5.3. [Bài gốc](https://arxiv.org/abs/2306.00978), [toàn văn](https://arxiv.org/html/2306.00978v6). | Cung cấp phương pháp lượng tử hóa và lý do dữ liệu đi qua mạng ảnh hưởng thống kê hiệu chuẩn. | TV1 thay dữ liệu đưa vào, không thay thuật toán AWQ. Bài này không xác nhận giả thuyết chọn theo lỗi gõ tiếng Việt của nhóm. |
| **He và cộng sự, NeurIPS 2025, Preserving LLM Capabilities through Calibration Data Curation: From Analysis to Optimization** | COLA kết hợp chọn nguồn, xử lý dữ liệu và chọn mẫu đại diện/đa dạng trong không gian activation; §4.2 dùng random projection và phân cụm. [Kỷ yếu](https://proceedings.neurips.cc/paper_files/paper/2025/hash/54dcf25318f9de5a7a01f0a4125c541e-Abstract-Conference.html), [toàn văn §4](https://arxiv.org/html/2510.10618v1). | Khẳng định tuyển chọn dữ liệu hiệu chuẩn là hướng đã có nghiên cứu. Gợi ý phải kiểm soát nguồn và tính đại diện. | Tiêu chí của nhóm là chênh NLL trên cặp chuẩn/lỗi với cùng mục tiêu, không phải độ phủ cụm activation. Chưa so sánh trực tiếp với COLA nên không tuyên bố vượt COLA. |
| **Yang và cộng sự, Findings EMNLP 2026, Target-Aware Calibration Data Selection for Preserving Uncertainty in Quantized Language Models** | DPQ dùng dự đoán full precision, chẳng hạn khoảng cách giữa hai xác suất đáp án cao nhất, để phối hợp mẫu nhiều bất định với mẫu neo. Mục tiêu bảo toàn phụ thuộc tác vụ; xem Algorithm 1 và §4. [Kỷ yếu](https://aclanthology.org/2026.findings-emnlp.670/), [toàn văn](https://aclanthology.org/2026.findings-emnlp.670.pdf). | Có giao thoa ở việc chấm kho bằng mô hình gốc và pha mẫu có tín hiệu cao với phần dữ liệu chung. | Độ nhạy với lỗi gõ đo bằng chênh NLL không đồng nhất với bất định đáp án. Nhóm đo accuracy đọc hiểu và dùng AWQ; chưa chứng minh bảo toàn confidence/abstention hoặc ưu thế so với DPQ. |

**Phạm vi đóng góp dự kiến:** kiểm chứng có đối chứng trong bối cảnh lỗi gõ tiếng Việt, cùng quy trình tái lập và phân tích chi phí. Ba bài này chưa đủ để tuyên bố thuật toán mới hoàn toàn hay ưu thế so với mọi phương pháp tuyển chọn trước đó. Đây là định vị của nhóm dựa trên phần đã đọc, không phải kết luận từ một tổng quan hệ thống.

## Phương pháp cố định trước test

Mô hình gốc là [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct). Chạy ở FP16, không lượng tử hóa khi chấm độ nhạy, `eval()` và `inference_mode()`, tắt KV cache. Tokenizer và trọng số dùng cùng commit SHA 40 ký tự; notebook ghi SHA trước khi chạy. Dùng văn bản thô, không chat template, BOS/EOS hay special token bổ sung. Đây là protocol chấm continuation, không thay prompt trắc nghiệm của TV4.

Với mỗi ID, TV2 bàn giao prefix chuẩn `x`, hai prefix có lỗi và continuation sạch `t`. Tokenize `t` **một lần**, lấy đúng 64 token đầu rồi ghép nguyên dãy đó sau từng prefix được tokenize riêng. Prefix phải có ít nhất một token. Nếu một biến thể vượt 512 token kể cả `t`, dừng và yêu cầu thu ngắn cửa sổ văn bản chung trước khi tạo lại lỗi; không âm thầm cắt các prefix khác nhau. Continuation ngắn hơn 64 token cũng bị từ chối. Khoảng trắng ở ranh giới phải được giữ nguyên trong dữ liệu.

Với `m = 64`:

\[
L(t\mid x)=-\frac{1}{m}\sum_{j=1}^{m}\log p_{\mathrm{FP16}}(t_j\mid x,t_{<j}),\qquad
s_e(x)=L(t\mid x_e)-L(t\mid x).
\]

`e` là từng loại lỗi, không gộp hai điểm. Giá trị âm được giữ nguyên. Loss lớn trên câu có lỗi chưa đủ kết luận nhạy: cần trừ loss chuẩn của chính cùng ID.

### Mask và dịch nhãn nhân quả

- `input_ids = prefix_ids + target_ids`; `labels = [-100] * len(prefix_ids) + target_ids`.
- Padding bên phải có `attention_mask=0`, `labels=-100`. Prefix có attention bằng 1 dù không đóng góp trực tiếp vào loss.
- Logit ở vị trí `len(prefix_ids)-1` dự đoán **token đầu tiên của t**. Tính loss trên `logits[:, :-1]` và `labels[:, 1:]` để không bỏ sót token này.
- Tính cross entropy bằng FP32 tại các vị trí có nhãn; lấy trung bình riêng từng chuỗi, không dùng một loss trung bình chung cho batch.
- Một loss chuẩn được dùng lại cho hai phép trừ. Mỗi ID có ba điều kiện, mỗi điều kiện 64 nhãn. Kho 1.000 đoạn cần 3.000 lượt chuỗi, không phải 4.000 lượt.
- Lưu target hash, prefix length, token IDs, ba loss và hai điểm. Bộ kiểm tra so sánh với giá trị giải tích và loss có mask của một Qwen2 nhỏ khởi tạo ngẫu nhiên.

### Ba bộ chọn mẫu

| ID phương pháp | Token chuẩn | Token bỏ dấu | Token đảo ký tự |
| --- | ---: | ---: | ---: |
| `clean_random` | 65.536 | 0 | 0 |
| `mixed_random` | 32.768 | 16.384 | 16.384 |
| `mixed_sensitive` | 32.768 | 16.384 | 16.384 |

Mỗi phương pháp có seed **17, 42, 2026**. Trong từng stratum nguồn/chủ đề, tính hạn ngạch một phần tư bằng tỷ trọng số ứng viên, dùng largest remainder để tổng bằng 16.384. Phần chuẩn hỗn hợp nhận hai lần hạn ngạch đó; chuẩn ngẫu nhiên nhận bốn lần. Nhờ vậy hai hỗn hợp khớp token theo từng loại lỗi và từng stratum.

`mixed_sensitive` xếp giảm dần điểm riêng của từng lỗi trong từng stratum, giữ `ceil(0,25 × N)` ID; hòa điểm phân xử bằng ID. Sau đó xáo trộn trong nhóm cao theo seed và lấy **không hoàn lại trong mỗi loại**. Hai hỗn hợp dùng cùng các ID chuẩn, token chuẩn, thứ tự và phép cắt chuẩn. Cùng ID gốc có thể xuất hiện ở các loại khác nhau; không lặp lại cùng `(ID, loại)` trong một manifest.

Đếm token sau xử lý, không dùng số ký tự hay số chuỗi thay ngân sách. Để khớp số token chính xác, có thể bỏ bớt **đuôi continuation** của các chuỗi đã chọn, nhưng giữ toàn bộ prefix (kể cả lỗi) và ít nhất một token continuation. Không nối nhiều tài liệu thành một chuỗi. Nếu không đủ dung lượng nhóm cao hoặc hạn ngạch quá nhỏ để giữ prefix, chương trình dừng; không tự lặp mẫu, nới ngưỡng hoặc dùng mẫu điểm thấp. Mọi cắt ngắn được ghi trong manifest. Việc rút continuation khi hiệu chuẩn có thể ảnh hưởng kết quả và cần TV1/TV2 báo phân bố độ dài ở tuần 2.

Manifest lưu **token IDs dùng trực tiếp** cho TV3. Không decode rồi tokenize lại: ranh giới ghép riêng `x/t` có thể thay đổi và làm lệch ngân sách. AWQ dùng mọi token giữ lại, kể cả prefix; mask loss chỉ phục vụ chấm độ nhạy.

## Chi phí và bàn giao tiếp theo

`run.json` lưu cấu hình, hash dữ liệu/mã, revision, phiên bản thư viện, thiết bị, thời gian chấm mỗi phiên và peak CUDA allocation. `selection_summary.json` lưu thời gian chọn mẫu. Thời gian chấm không gồm tải mô hình hay tải dữ liệu; không suy ra VRAM từ phép đo CPU. Nếu tiến trình bị hệ điều hành hủy đột ngột trước khi ghi phiên, thời gian phần bị mất chưa được tính và phải bổ sung từ log vận hành.

TV2 cần cung cấp kho có provenance, hai biến thể prefix, loại trùng/gần trùng và nhật ký ý nghĩa. TV3 chốt image Kaggle, revision, thư viện và lượt GPU rồi chạy pilot 20 đoạn. Sau khi pilot hợp lệ, chấm toàn kho một lần, tạo 9 manifest và chuyển token IDs cho TV3. Dữ liệu hoặc cấu hình thay đổi phải tạo thư mục chạy mới. Những việc chờ phụ thuộc này chưa được đánh dấu hoàn tất.
