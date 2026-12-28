# Nhật ký kiểm tra chéo TV4

## Tuần 3 · Nghiệm thu kỹ thuật

[Lệnh đối chiếu CPU](../../scripts/close_week3.py) kiểm các ZIP đầu vào và đầu ra trước khi tính lại. [Danh mục SHA-256](week3_checks.json) lưu cả đường dẫn trong gói riêng tư. Tìm dự đoán gốc trong `outputs/week3/tv3/tv3_week3_test.zip`, thư mục `per_item/`. Khóa ghép gồm `item_id`, `condition`, `config_id`, `seed`. Kiểm thêm `passage_id` và nhãn khi đối chiếu câu chuẩn.

| Nội dung | Bằng chứng và phép kiểm |
|---|---|
| Kho hiệu chuẩn | Tạo lại token 1.000 đoạn, 9 manifest và đối chiếu [mã lượt, trọng số](../../data/tv3/week3/checkpoints.csv) với log và dữ liệu nạp lại. R và S dùng chung phần chuẩn trong từng seed. |
| H1a, H1b | [Số token câu hỏi](../../data/tv2/week3/test_summary.json) và bốn điểm của F cho từng câu. Tính biên nhãn đúng, sau đó tính hạng lại trong từng mẫu bootstrap theo đoạn. |
| H2, H3 | Từ [30 lượt](../results/week3/by_seed.csv) ghép 14.120 dòng. Đối chiếu [mức giảm và G](../results/week3/effects.csv) với [bảng R/S](../results/week3/rs_comparison.csv). Mỗi loại lỗi và mỗi seed nhận trọng số bằng nhau. Đơn vị `pp` là điểm phần trăm. |
| CT08 | Tính lại 18 giá trị chênh lệch cosine từ [vector từng lớp](../results/current/ct08_all.json) cho dev. [Bảng so sánh](../results/week3/ct08_dev.csv) gồm ba seed, hai lỗi và các lớp 0, 14, 27. |
| INV/DIR | Bốn tệp `behavioral/*.json` trong ZIP test chứa 320 dự đoán. [12 tỷ lệ](../results/week3/behavioral.csv) cùng dùng mẫu số 20 nhóm, tính riêng với G. |
| Tài nguyên | [Benchmark dev](../results/week3/benchmark.csv) dùng 4 mô hình, 20 prompt, 3 lượt đo, 64 token khi ép độ dài. [Log test](../../data/tv3/week3/results.json) có thời gian cho 20.558/21.230 dự đoán. Thiếu thời gian và đỉnh VRAM của 672 câu F trước khi ngắt. |
| S17 | [Phiên TV4](../results/week3/summary.json) chấm mới sau TV3 với cùng mã checkpoint và prompt. So đủ 711/709/703 câu, 8.492 điểm, không đổi đáp án, sai lệch tối đa 0. Kiểm được tính riêng biệt của hai lượt chạy. Metadata không định danh người vận hành phiên TV4. |

### Rà định tính sau test

**TV1.** Trong 105 cặp R17/S17 chỉ một bản đúng trên câu nhiễu, 53 cặp đã có cùng bên thắng ở câu chuẩn. [Bốn ví dụ](../../data/tv1/week3/rs17_examples.csv) lấy trong nhóm cả hai cùng đúng câu chuẩn, chọn biên F trên câu nhiễu có trị tuyệt đối nhỏ nhất cho từng loại lỗi và bên thắng. Xem `outputs/week3/tv1/test/examples.csv` để truy biên, log-xác suất nhãn đúng, lựa chọn cạnh tranh và kết quả hai seed còn lại. Ví dụ trượt tuyết `bele-b9eaf329fb3bd537-1` khi đảo ký tự có R đúng một mình ở seed 17 và 42, S đúng một mình ở seed 2026.

**TV2.** [96 ghi chú](../../data/tv2/week3/test_observations.csv) do Codex rà sau khi xem kết quả, gồm cả 29 lần đổi từ sai sang đáp án sai khác. Cột `source_caveat=1` đánh dấu 17 cặp thuộc 15 câu có điểm cần thận trọng trong nguồn hoặc phép suy luận. Chẳng hạn `bele-967bb21a1ed22899-1` hỏi thời điểm nhưng phương án nêu địa điểm, còn `bele-ae746496ce6d5e6c-2` viết tên khác đoạn đọc. Chưa thấy trường hợp nào trong mẫu buộc đổi nhãn chỉ vì lỗi gõ. Mẫu chỉ xét F đổi lựa chọn, không đại diện cho mọi cặp. Các ghi chú này tách khỏi hai phiếu dùng chung nguồn đánh giá trước test. Giữ nguyên toàn bộ danh sách đã khóa.

## Tuần 2 sau Kaggle

- Dùng tên C/R/S của TV1 và revision Qwen đã ghim. TV2 đã khóa phiên bản, có 177/177/175 câu dev. [Thông tin kiểm duyệt](../../docs/tv2_week2.md) nêu rõ giới hạn về tính độc lập của hai phiếu.
- [TV3](../../docs/tv3_week2.md) đã hoàn tất chín checkpoint và CT08. Đã đối chiếu R42 với lần chạy thứ hai và kiểm tra lại metadata AWQ qua 27 mã thực thi. Các bản chép dự đoán trong thư mục mốc tiến độ chỉ dùng kiểm tính nhất quán.
- [TV4](../../docs/tv4_week2.md) đã kiểm tra toàn bộ dự đoán và đối chiếu G với TV1. Ngày 28/12/2026, lượt nạp lại S17 trên T4 khớp 56 đáp án và 224 điểm. [Bản ghi nhập](../results/reload_check/import.json) lưu mã ZIP, bốn tệp nguồn và các mã thực thi. Kết quả chạy lại chỉ dùng kiểm chứng, không cộng thêm vào 5.290 dự đoán dev.
- Chạy lại kiểm tra của TV2 với metadata AWQ chính. Đủ 9 mã lượt, khớp 352 cặp TIR và 80 đầu vào phụ. Bảng R/S của TV1 và bốn tệp thống kê dev tính lại khớp bản đã lưu. [Biên bản kỹ thuật](day14_protocol_freeze.md) đạt 6/6. [Giao thức ngày 14](day14_team_decision.md) đã chốt, gồm 320 dự đoán INV/DIR riêng. Nhóm chấp nhận kết quả phân xử ngày 27/12 và hủy lượt đọc độc lập bổ sung. Test vẫn khóa.

## Tuần 1 tại thời điểm bàn giao

Ghi nhận các điểm lệch/phụ thuộc giữa các thành viên (TV4 không tự ý đổi quy tắc của TV1/TV2/TV3).

| Hạng mục | Chi tiết phát hiện | Cần ai xử lý | Trạng thái |
| --- | --- | --- | --- |
| **Tên ID cấu hình** | Mã TV1 (`vi_typo_calib/selection.py`) dùng `clean_random`, `mixed_random`, `mixed_sensitive`, trong khi plan TV4 tạm ghi `std_random`, `mix_random`, `mix_sensitivity`. TV4 đang dùng đúng ID của TV1 (`eval/config/eval.yaml`) và ghi bảng alias. | **TV1**, **TV3** | Chờ xác nhận thống nhất 1 bộ tên duy nhất |
| **Trạng thái dữ liệu TV2** | `data/tv2/version.json` đang ở `status = "pending_independent_review"` vì TV1 và TV2 chưa hoàn tất đọc độc lập `review_tv1.csv` / `review_tv2.csv` (100 cặp). Kết quả Tuần 1 của TV4 gắn nhãn chạy trên bản v1 chưa khóa; cần chạy lại khi TV2 đóng băng. | **TV1**, **TV2** | TODO: chờ TV1+TV2 hoàn tất rà nghĩa |
| **10 câu thiếu `swap_adjacent`** | `data/tv2/missing_pairs.json` có 10 câu `no_eligible_word` (2 ở `dev`: `bele-4b9bccaf6180f4f1-1`, `bele-b21489501e94be94-1`; 8 ở `test`). TV4 giữ nguyên (dev `swap_adjacent` = 178 câu) và `qa_checks.py` báo giao ID 3 điều kiện = 178. | **TV2** (xác nhận giữ nguyên khi đóng băng) | Đã xử lý tường minh trong mã TV4 |
| **Commit SHA mô hình gốc** | TV2 đã khóa tokenizer tại `Qwen/Qwen2.5-1.5B-Instruct@989aa7980e4cf806f80c7fef2b1adb7bc71aa306`. TV4 đang ghim đúng SHA này trong `eval/config/eval.yaml` và kiểm tra `model.config._commit_hash`. | **TV1**, **TV3** | Chờ xác nhận dùng chung SHA này cho toàn nhóm |
| **Checkpoint 4-bit thử & backend AWQ** | Chưa có đường dẫn checkpoint AWQ W4A16 thử và danh sách gói lượng tử hóa (`llmcompressor` / `compressed-tensors` hay `autoawq`) từ TV3 để nạp lại trên Kaggle. | **TV3** | TODO: chờ TV3 bàn giao checkpoint & lockfile |
| **Lượt chạy GPU (~16 GB VRAM)** | Máy cục bộ của TV4 chỉ có RTX 3050 4 GB + PyTorch CPU, không chạy được FP16 Qwen2.5-1.5B. Cần lượt GPU Kaggle T4/P100 để chạy `eval/notebooks/tv4_week1_kaggle.ipynb`. | **TV3** (điều phối lịch GPU) & **TV4** | Đã chạy kiểm chứng trên Kaggle T4 |
| **Lỗi tràn `NaN` với `fp16 + eager` trên Tesla T4** | Thực nghiệm trên Kaggle Tesla T4 (`torch 2.11.0+cu130`, `transformers 4.57.1`): `Qwen2.5-1.5B-Instruct` với `float16 + attn_implementation="eager"` sinh toàn bộ `NaN` logits (cả khi bật và tắt deterministic); đổi sang `attn_implementation="sdpa"` cho kết quả hữu hạn và khớp `fp32`. TV1 (`vi_typo_calib/models.py`) hiện đang đặt `eager` nên cần kiểm tra/cập nhật khi chạy thật trên T4. | **TV1**, **TV3** | Đã sửa sang `sdpa` ở TV4; báo TV1/TV3 |
