# Kế hoạch nghiên cứu hiệu chuẩn LLM trong 3 tuần

**Lựa chọn dữ liệu hiệu chuẩn** theo độ nhạy với lỗi gõ nhằm bảo toàn khả năng đọc hiểu tiếng Việt của LLM sau lượng tử hóa 4-bit.

Nhóm 4 người hoàn thành một quy trình tái lập được, so sánh ba cách chọn dữ liệu hiệu chuẩn trên cùng mô hình và báo cáo cả chất lượng lẫn chi phí triển khai. Phân công dùng ký hiệu TV1–TV4 để nhóm điền tên. Ngày 1 là ngày bắt đầu thống nhất của nhóm.

Kế hoạch làm việc dự kiến khoảng 12–15 giờ/người/tuần, cộng thời gian máy chạy tự động. Lịch GPU giả định một phiên có khoảng 16 GB VRAM được dùng lần lượt. Đến ngày 3, nhóm dùng thời gian chạy thử và hạn mức thực tế để xác nhận quy mô.

## Phạm vi thực hiện

| Nội dung | Phạm vi thực hiện |
| --- | --- |
| Mô hình chính | Qwen2.5-1.5B-Instruct. Bản 3B là mở rộng sau khi đủ kết quả chính và kiểm tra VRAM. |
| Phương pháp lượng tử hóa | AWQ W4A16. Chốt phiên bản thư viện, group size, dtype và backend sau chạy thử. |
| Đối chứng | FP16 và ba cách chọn dữ liệu hiệu chuẩn. Ba seed cho mỗi cách, tổng cộng 9 bản 4-bit chính. |
| Ngân sách hiệu chuẩn | 65.536 token hữu ích mỗi bản, tối đa 512 token/chuỗi. Đếm sau tokenization và xử lý độ dài. |
| Kết quả cuối kỳ | Mã nguồn và cấu hình, dữ liệu có nguồn gốc, checkpoint, kết quả từng câu, báo cáo, slide và minh họa chạy thực tế. |

## Phân công trách nhiệm

| TV | Trách nhiệm chính | Kiểm tra chéo và phần viết |
| --- | --- | --- |
| TV1 | Thiết kế nghiên cứu, đọc bài liên quan, tính điểm nhạy và chọn mẫu. | Kiểm tra dữ liệu cùng TV2. Viết động cơ, nghiên cứu liên quan và phương pháp. |
| TV2 | Thu thập văn bản, chia dữ liệu, tạo lỗi gõ và kiểm tra giữ nguyên ý nghĩa. | Kiểm tra bảng đánh giá cùng TV4. Viết phần dữ liệu và cách tạo nhiễu. |
| TV3 | Môi trường, lượng tử hóa, lưu checkpoint và điều phối lượt GPU. | Kiểm tra mã chọn mẫu cùng TV1. Viết thiết lập thực nghiệm và chi phí tính toán. |
| TV4 | Chấm trắc nghiệm, thống kê, đo tốc độ/bộ nhớ và tích hợp báo cáo. | Kiểm tra checkpoint cùng TV3. Viết kết quả, hạn chế và ghép slide. |

**Tiêu chí hoàn thành** là thí nghiệm có đối chứng và có thể kiểm tra lại. Khi phương pháp đề xuất cho kết quả ngang hoặc thấp hơn đối chứng, nhóm vẫn phân tích nguyên nhân và báo cáo đầy đủ.

## Thiết kế thí nghiệm

Được chốt trước khi chạy tập kiểm thử cuối.

| Cấu hình | Tập hiệu chuẩn | Phép so sánh cần trả lời |
| --- | --- | --- |
| FP16 | Mô hình gốc, một lần đánh giá tham chiếu. | Mức chất lượng trước lượng tử hóa trên từng loại đầu vào. |
| Chuẩn ngẫu nhiên | 100% token từ văn bản chuẩn. | Mốc của quy trình hiệu chuẩn thông thường. |
| Hỗn hợp ngẫu nhiên | 50% token chuẩn, 25% bỏ dấu, 25% lỗi đảo ký tự. Lấy mẫu ngẫu nhiên. | Đưa đầu vào có lỗi vào hiệu chuẩn có tác dụng gì? |
| Hỗn hợp theo độ nhạy | Cùng tỷ lệ 50/25/25. Chọn mẫu có lỗi trong nhóm 25% điểm nhạy cao nhất, theo từng nguồn hoặc chủ đề. | Tiêu chí chọn mẫu có giúp hơn hỗn hợp ngẫu nhiên? |

Ba tỷ lệ và ngưỡng 25% là lựa chọn khởi đầu của kế hoạch. Mỗi seed dùng chung phần văn bản chuẩn giữa hai cấu hình hỗn hợp, cùng số token cho từng loại lỗi và cùng hạn ngạch nguồn/chủ đề. Trong nhóm điểm cao, lấy mẫu theo seed để đo độ dao động. Nếu điều chỉnh bằng validation, ghi lại rồi cố định trước test.

TV2 chuẩn bị khoảng 1.000 đoạn ứng viên từ văn bản tiếng Việt có nguồn rõ ràng, chẳng hạn Wikipedia. Chia theo tài liệu gốc, loại trùng và gần trùng với bộ đánh giá trước khi tạo biến thể. TV1 chấm điểm cả kho một lần và lưu lại để dùng cho các seed.

Điểm nhạy đo mức tăng loss khi dự đoán cùng phần tiếp nối, tính riêng từng loại lỗi. Với mỗi đoạn, tách phần đầu x và phần tiếp nối t khoảng 64 token. Tạo lỗi trên x, rồi chạy FP16 để tính loss trung bình của t trong hai điều kiện. Các token của x được che khỏi loss. Ghép cùng dãy token t sau từng prefix để giữ mục tiêu dự đoán giống nhau.

$$

s(x)= \operatorname{loss}_{\mathrm{FP16}}\!\left(t\mid x_{\text{có lỗi}}\right) -\operatorname{loss}_{\mathrm{FP16}}\!\left(t\mid x_{\text{chuẩn}}\right).

$$

Điểm này phản ánh độ nhạy với lỗi của mô hình gốc. Giá trị của nó đối với lượng tử hóa là giả thuyết được kiểm chứng bằng đối chứng hỗn hợp ngẫu nhiên. Tăng điểm chọn mẫu không bảo đảm tăng accuracy.

| Loại đầu vào | Quy tắc khởi đầu |
| --- | --- |
| Chuẩn | Giữ văn bản gốc đã làm sạch. |
| Bỏ dấu | Bỏ dấu ở khoảng 10% từ có dấu. Ghi tỷ lệ thực tế sau làm tròn theo độ dài câu. |
| Lỗi gõ | Đảo hai ký tự kề nhau trong khoảng 5% từ có ít nhất 4 ký tự. Chọn vị trí làm thay đổi từ. |

Khi kiểm thử đọc hiểu, chỉ tác động lên câu hỏi. Giữ đoạn văn, các lựa chọn và nhãn đáp án đúng như nguồn. Bảo vệ số và tên riêng đã đánh dấu. TV1 và TV2 kiểm tra các biến thể có mơ hồ hoặc đổi nghĩa. Quyết định giữ/loại được ghi trước khi xem dự đoán test, áp dụng giống nhau cho mọi mô hình.

## Tuần 1

Hoàn thành dữ liệu, môi trường và một vòng chạy thử từ đầu đến cuối.

| TV | Công việc theo ngày | Đầu ra bàn giao vào cuối tuần |
| --- | --- | --- |
| TV1 | Ngày 1–2 đọc AWQ và các bài về chọn dữ liệu hiệu chuẩn, viết ba câu hỏi nghiên cứu. Ngày 3–5 cài điểm nhạy với cùng continuation, thử trên 20 đoạn và kiểm tra mask. Ngày 6–7 chấm kho ứng viên, tạo mã chọn mẫu theo seed. | Mô tả phương pháp, bảng đối chiếu nghiên cứu liên quan, mã tính điểm và bảng điểm theo ID. |
| TV2 | Ngày 1–3 thu thập và chuẩn hóa 1.000 đoạn, lưu nguồn và ID tài liệu. Tạo manifest chia dữ liệu. Ngày 4–5 cài hai loại lỗi và tham số seed. Ngày 6–7 cùng TV1 kiểm tra mẫu, sửa quy tắc và đóng băng dữ liệu. | Kho ứng viên, mã tạo lỗi, manifest dev/test, nhật ký loại trùng và kiểm tra ý nghĩa. |
| TV3 | Ngày 1–2 tạo môi trường, tải mô hình và thử AWQ trên 8–16 chuỗi. Ngày 3 lưu rồi nạp lại checkpoint để đánh giá. Ngày 4–5 ghi thời gian, VRAM và xử lý lỗi tương thích. Ngày 6–7 tạo runner theo cấu hình và cơ chế lưu tiến độ. | Môi trường khóa phiên bản, checkpoint chạy thử, cấu hình lượng tử hóa và dự toán giờ GPU. |
| TV4 | Ngày 1–3 dựng bộ chấm Belebele tiếng Việt và kiểm tra nhãn thủ công trên 20 câu. Ngày 4–5 chạy FP16 trên dev, kiểm tra prompt và token nhãn đáp án. Ngày 6–7 nhận checkpoint của TV3, kiểm thử đường đi dữ liệu đến kết quả. | Mã đánh giá, prompt cố định, kết quả từng câu dạng bảng và mẫu đo bộ nhớ/độ trễ. |

**Ngày 1** cả nhóm chốt ID cấu hình, seed 17/42/2026, trách nhiệm viết và lịch GPU. TV2 bàn giao 20 đoạn mẫu sớm để TV1 và TV4 lập trình song song. TV3 bàn giao checkpoint chạy thử ngay sau khi nạp lại thành công.

**Ngày 3** TV3 báo tổng thời gian dự kiến từ chạy thử. Nhóm xác nhận quota đủ cho 9 lần lượng tử hóa, đánh giá và khoảng 25% dự phòng. Nếu AWQ vướng tương thích sau hai ngày xử lý, kiểm tra một triển khai khác. Khi cần chuyển sang GPTQ, chốt trước ngày 5 và áp dụng đồng nhất cho các cấu hình.

**Ngày 7** nghiệm thu bằng một vòng nhỏ gồm tạo dữ liệu, chọn mẫu, lượng tử hóa, nạp lại và chấm điểm. TV1 kiểm tra mask loss, TV2 kiểm tra ID và dữ liệu, TV3 kiểm tra checkpoint, TV4 kiểm tra kết quả câu hỏi.

Mẫu kiểm tra dữ liệu gồm ít nhất 100 câu hỏi biến thể, chia đều hai loại lỗi, do TV1 và TV2 đọc độc lập rồi giải quyết bất đồng. Với câu còn mơ hồ, sửa quy tắc hoặc ghi quyết định loại cặp. Giữ các mẫu minh họa và số lượng bị loại trong báo cáo.

## Tuần 2

Hoàn thành các lần lượng tử hóa chính và kiểm tra kết quả trên validation.

| TV | Công việc theo ngày | Đầu ra bàn giao vào cuối tuần |
| --- | --- | --- |
| TV1 | Ngày 8 chốt bảng điểm và ba bộ chọn mẫu. Ngày 9–11 kiểm tra so sánh công bằng giữa hai hỗn hợp, tính chi phí chọn mẫu. Ngày 12–14 viết phương pháp và dùng đối chứng hỗn hợp ngẫu nhiên để phân tích vai trò của tiêu chí chọn mẫu. | Manifest hiệu chuẩn cho từng seed, mô tả thuật toán và bảng chi phí chấm điểm. |
| TV2 | Ngày 8–9 kiểm tra tổng token hữu ích sau tokenize/cắt/đóng gói cho từng cấu hình. Ngày 10–12 rà nguồn, trùng lặp và câu có lỗi đáng ngờ trên dev. Ngày 13–14 kiểm tra đóng băng dữ liệu test trước khi có dự đoán. | Báo cáo phân bố nguồn/độ dài/loại lỗi, bảng token và phiên bản dữ liệu cuối. |
| TV3 | Ngày 8–10 chạy ba cấu hình ở seed 17 và đánh giá dev sau mỗi bản. Ngày 11–13 chạy seed 42 và 2026 khi vòng đầu hợp lệ. Ngày 14 kiểm kê checkpoint, log và lượt cần chạy lại. | 9 checkpoint chính, log thời gian/VRAM, manifest lượt chạy thành công hoặc thất bại. |
| TV4 | Ngày 8–10 kiểm tra đầu ra seed đầu tiên trên dev và mã thống kê. Ngày 11–13 kiểm tra đủ dự đoán, ghép ID đúng, chạy lại một phần trên checkpoint đã tải lại. Ngày 14 chốt tập test, prompt và quy trình phân tích. | Bảng kiểm chất lượng lượt chạy, mã bootstrap theo đoạn văn, biểu đồ thử trên dev. |

| Khoảng ngày | Ưu tiên sử dụng GPU | Phụ thuộc trước khi chạy |
| --- | --- | --- |
| 8–10 | Ba bản 4-bit của seed 17 | Kho ứng viên và mã chọn mẫu đã chốt. |
| 11–13 | Sáu bản của seed 42 và 2026 | Vòng seed 17 đã nạp lại và chấm đúng. |
| 14 | Lượt lỗi và lượt kiểm chứng | Kiểm kê log, trạng thái và quota còn lại. |

Một lượt GPU có một người vận hành do TV3 điều phối. Những người khác làm dữ liệu, thống kê và viết bằng CPU trong thời gian đó. Sau mỗi lượt, lưu checkpoint, cấu hình, log và dự đoán vào nơi nhóm dùng chung. Khi notebook mất phiên, tiếp tục từ trạng thái đã hoàn tất.

Tổng ngân sách dự kiến gồm thời gian chấm điểm kho ứng viên, 9 lần lượng tử hóa, đánh giá FP16 cùng 9 checkpoint và benchmark. Dùng thời gian đo ở tuần 1 để tính lại, cộng khoảng 25% dự phòng. Số giờ GPU thực tế và quota của tài khoản quyết định khả năng hoàn thành lịch.

**Cổng ngày 14** yêu cầu các cấu hình chính đủ ba seed và mỗi bản nạp lại được. Quyết định thí nghiệm bổ sung được đưa ra trên validation. Nhóm lưu biên bản chốt protocol trước lần chạy test cuối.

## Tuần 3

Hoàn thành đánh giá cuối, phân tích và bàn giao báo cáo cùng mã nguồn.

| TV | Công việc theo ngày | Đầu ra cuối cùng |
| --- | --- | --- |
| TV1 | Ngày 15–17 đọc kết quả và phân tích các trường hợp chọn mẫu gây giảm chất lượng. Ngày 18–19 hoàn thiện phương pháp, nghiên cứu liên quan và giới hạn tính mới. Ngày 20–21 cùng nhóm phản biện và diễn tập. | Phần phương pháp và thảo luận, lời giải thích cho kết quả thuận lợi hoặc bất lợi. |
| TV2 | Ngày 15–17 thống kê câu hợp lệ và loại lỗi trên dữ liệu đã chốt, đối chiếu checksum phiên bản. Ngày 18–19 viết phần dữ liệu, chuẩn bị ví dụ có nguồn. Ngày 20–21 kiểm tra gói dữ liệu và tái lập một bước tiền xử lý. | Dữ liệu có manifest, bộ tạo lỗi, bảng thống kê và ví dụ phân tích đã kiểm tra ý nghĩa. |
| TV3 | Ngày 15–17 điều phối đánh giá test và đo VRAM/độ trễ. Ngày 18–19 cùng TV4 tái lập một cấu hình từ checkpoint đã lưu. Ngày 20–21 chuẩn bị chạy minh họa và hướng dẫn cài đặt. | Checkpoint có log, số đo tài nguyên, README và minh họa suy luận thực tế. |
| TV4 | Ngày 15–17 chấm test cho FP16 và 9 bản 4-bit, tính khoảng tin cậy và vẽ biểu đồ. Ngày 18–19 tích hợp các phần viết. Ngày 20–21 ghép slide, rà bảng số và diễn tập trình bày. | Kết quả từng câu, bảng tổng hợp, báo cáo, slide và nhật ký tái lập. |

Belebele tiếng Việt có 900 câu. Nhóm chia cố định theo đoạn văn gốc thành khoảng 20% dev và 80% test, rồi mới sinh biến thể. Số câu thực tế tùy kích thước nhóm đoạn văn. Báo cáo đây là phép chia nội bộ từ benchmark, kèm ID và số câu của từng phần. Kết quả cuối phản ánh phần test giữ lại.

Mỗi checkpoint được chấm trên ba điều kiện đầu vào chuẩn, bỏ dấu và lỗi gõ. Nếu test có khoảng 720 câu, tổng khối lượng xấp xỉ 10 × 720 × 3 = 21.600 dự đoán. FP16 dùng một bộ kết quả tham chiếu chung. Mỗi câu của mọi cấu hình sử dụng cùng biến thể lỗi và prompt.

TV4 chọn đáp án theo log-prob của nhãn A/B/C/D trong cùng mẫu chat. Kiểm tra cách tokenizer mã hóa nhãn. Nếu nhãn gồm nhiều token, cộng log-prob theo cùng quy tắc. Lưu cả bốn điểm, nhãn dự đoán và đáp án đúng để phát hiện lỗi chấm.

Chỉ số chính là accuracy từng điều kiện và chênh lệch giữa hỗn hợp theo độ nhạy với hỗn hợp ngẫu nhiên. Báo cáo trung bình và độ lệch chuẩn qua ba seed. Bootstrap theo cụm đoạn văn, giữ cặp cùng câu giữa các cấu hình và biến thể lỗi, để ước lượng khoảng tin cậy 95% của chênh lệch trung bình qua seed. Ba seed mô tả độ dao động thực nghiệm, mức khái quát còn hạn chế.

TV3 đo bộ nhớ đỉnh, thời gian chọn mẫu, thời gian hiệu chuẩn và độ trễ. Benchmark FP16 cùng ba cấu hình ở seed 17 trên cùng GPU/backend, với ít nhất 20 prompt cố định, warm-up và ba lượt đo. Báo riêng thời gian đến token đầu, tốc độ sinh và số token sinh thực tế. Ghi mọi khác biệt về thiết bị hoặc cấu hình chạy.

**Ngày 18** hoàn tất bảng kết quả chính. Ngày 20 hoàn tất gói bàn giao. Ngày 21 dành cho kiểm tra cuối và diễn tập, với mỗi người trình bày phần mình phụ trách.

## Các quyết định dự phòng

Giúp giữ được câu hỏi nghiên cứu khi thời gian hoặc tài nguyên thay đổi.

| Tình huống | Cách xử lý và người chịu trách nhiệm |
| --- | --- |
| VRAM hoặc quota thiếu | TV3 giảm batch/microbatch, thử offload và đo lại. Nếu cần giảm độ dài hoặc ngân sách token, chốt sớm và áp dụng đồng nhất, chạy lại các cấu hình bị ảnh hưởng. Ưu tiên mô hình 1,5B và đối chứng chính. |
| Lỗi gõ làm đổi nghĩa | TV2 cùng TV1 kiểm tra trước khi xem dự đoán test, giảm mức lỗi hoặc loại cặp theo quy tắc chung. Ghi số lượng, lý do và phạm vi dữ liệu còn lại. |
| FP16 gần mức đoán ngẫu nhiên | TV4 kiểm tra prompt, nhãn và tokenization trên dev. TV3 thử 3B nếu tài nguyên phù hợp và quyết định trước ngày 5. Báo hạn chế khi khả năng mô hình gốc quá thấp. |
| Chênh lệch nhỏ hoặc trái kỳ vọng | TV1 và TV4 kiểm tra khoảng tin cậy, phân bố điểm và trường hợp lỗi. Báo đầy đủ cả ba seed và giữ kết luận theo bằng chứng. |
| Trùng ý tưởng với nghiên cứu trước | TV1 đối chiếu cơ chế chấm điểm, dữ liệu và chỉ số ngay tuần 1. Mô tả đóng góp là kiểm chứng trong bối cảnh tiếng Việt và bộ thí nghiệm tái lập nếu mức mới về thuật toán còn hạn chế. |

## Gói bàn giao

Gói bàn giao gồm mã tạo dữ liệu, tính điểm và chọn mẫu, mã lượng tử hóa, mã chấm điểm và phân tích. Mỗi lượt lưu model revision, phiên bản thư viện, GPU, seed, ID dữ liệu, số token, tham số lỗi, cấu hình quantization, prompt, thời gian, bộ nhớ và đường dẫn checkpoint. TV1–TV4 cùng kiểm tra bằng checklist ngày 20.

- Báo cáo có câu hỏi nghiên cứu, nghiên cứu liên quan, dữ liệu, phương pháp, đối chứng, kết quả, chi phí tính toán và hạn chế.
- Ba biểu đồ chính thể hiện accuracy theo điều kiện đầu vào, chênh lệch của phương pháp đề xuất và chi phí chuẩn bị/triển khai. Mọi số liệu truy được về dự đoán hoặc log.
- Một người khác người vận hành chạy lại được phần đánh giá của một checkpoint. Tập test và các tham số lựa chọn được ghi phiên bản trước khi đánh giá cuối.
- Slide có khoảng 10–12 trang, phân công mỗi người trình bày phần chuyên môn. Minh họa gồm một câu chuẩn và một câu có lỗi, kèm cấu hình mô hình.

## Tài liệu tham khảo

Tài liệu dưới đây phục vụ đọc bài và kiểm tra triển khai. Các lịch ngày, tỷ lệ pha trộn, mức lỗi và ngưỡng chọn mẫu trong kế hoạch là thiết kế thực nghiệm cần xác nhận qua chạy thử. Bài toán tuyển chọn dữ liệu hiệu chuẩn đã có nghiên cứu trước [2–3], nên nhóm cần xác định phần đóng góp cụ thể.

[1] Lin và cộng sự. AWQ, phương pháp lượng tử hóa trọng số có xét activation. [Mở nguồn](https://arxiv.org/abs/2306.00978)

[2] He và cộng sự. Preserving LLM Capabilities through Calibration Data Curation. NeurIPS 2025. [Mở nguồn](https://proceedings.neurips.cc/paper_files/paper/2025/hash/54dcf25318f9de5a7a01f0a4125c541e-Abstract-Conference.html)

[3] Yang và cộng sự. Target-Aware Calibration Data Selection for Preserving Uncertainty in Quantized Language Models. Findings EMNLP 2026. [Mở nguồn](https://aclanthology.org/2026.findings-emnlp.670/)

[4] Qwen2.5-1.5B-Instruct, model card. [Mở nguồn](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)

[5] Belebele, dữ liệu đọc hiểu đa ngôn ngữ. [Mở nguồn](https://huggingface.co/datasets/facebook/belebele)

[6] LLM Compressor, ví dụ AWQ và cấu hình triển khai. [Mở nguồn](https://docs.vllm.ai/projects/llm-compressor/en/stable/examples/awq/)

