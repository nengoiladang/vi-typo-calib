# Biên bản đối chiếu câu `bele-e4963e8206d39259-2` trong `label_check_20.csv`

- **Mục đích kiểm tra**: Xác định đánh dấu `Sai` ở câu `bele-e4963e8206d39259-2` trong phiếu kiểm nhãn thủ công 20 câu `dev` (`eval/qa/label_check_20.csv`) là lỗi ánh xạ mã nguồn của TV4 hay lỗi bản dịch gốc của bộ benchmark `facebook/belebele` (`vie_Latn`).

## 1. Bằng chứng từ dữ liệu nguồn `data/tv2/dev.jsonl`

- `question_id`: `bele-e4963e8206d39259-2` (`document_id`: `bele-e4963e8206d39259`)
- Trường gốc `correct_answer_num` trong `data/tv2/dev.jsonl`: **`"3"`**
- Trường gốc `mc_answer3`: *"Chúng là những ngôn ngữ được xây dựng để cải thiện các trường hợp gặp khó khăn trong giao tiếp"*
- Nhãn sau chuẩn hóa của TV4 (`eval/data/belebele_vie.parquet` và `label_check_20.csv`): **`C`**

**Kết luận kỹ thuật về mã ánh xạ**: Bộ chuẩn hóa `eval/src/data_belebele.py` ánh xạ `"3" -> "C"` và ghép 4 cột lựa chọn `A..D` **đúng 100% theo dữ liệu gốc Belebele**, không có lỗi lệch chỉ số.

## 2. Nguyên nhân ngữ nghĩa

- Đoạn văn gốc khẳng định ngôn ngữ phụ trợ là ngôn ngữ nhân tạo/được xây dựng để hỗ trợ giao tiếp khi gặp khó khăn, tách biệt với ngôn ngữ tự nhiên/hữu cơ.
- Câu hỏi tiếng Việt trong bản gốc `facebook/belebele` (`vie_Latn`) dịch là: *"Nhận định nào sau đây mô tả **không chính xác** về ngôn ngữ phụ trợ?"* (dịch ngược cực phủ định từ bản gốc tiếng Anh *"accurately describes"*, khiến lựa chọn `C` là mô tả đúng với đoạn văn nhưng lại được gán làm đáp án của câu hỏi phủ định).

## 3. Quyết định phân xử nhóm (`data/tv2/adjudication.json` & `active_manifest.jsonl`)

- **Không sửa văn bản câu hỏi hay đáp án nguồn**: giữ nguyên `answer = "C"` trong `data/tv2/dev.jsonl` và giữ nguyên phiếu gốc `eval/qa/label_check_20.csv` (19 `Đúng`, 1 `Sai`, khóa `label_records_sha256` trong `data/tv2/version.json`).
- Vì cả `A` và `B` đều gán tính tự nhiên/hữu cơ trái định nghĩa ngôn ngữ phụ trợ trong khi `C` mô tả đúng, câu hỏi không có một đáp án sai duy nhất hợp lệ. Theo biên bản phân xử chung `data/tv2/adjudication.json`, câu `bele-e4963e8206d39259-2` được **loại đồng nhất khỏi cả 3 điều kiện cho mọi mô hình và mọi seed** thông qua `data/tv2/active_manifest.jsonl`. Sau [phân xử tuần 2](../../docs/tv2_week2.md), tập `dev` còn `177 / 177 / 175` câu và `175` ID chung cả 3 điều kiện.
- Ghi nhận trường hợp này vào phần **Hạn chế dữ liệu benchmark** trong báo cáo cuối kỳ.
