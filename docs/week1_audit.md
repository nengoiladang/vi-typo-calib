# Kiểm tra tuần 1 sau merge theo PLAN.md

> **Cập nhật 15/12/2026.** [Lượt Kaggle mới](week1_kaggle_results.md) đã bổ sung điểm Qwen, checkpoint AWQ, sáu bảng dev và Parquet khớp checksum. Báo cáo bên dưới ghi lại tình trạng ngày 10/12 trước khi nhận kết quả.

Ngày kiểm tra: **10/12/2026**, nhánh `main`, commit gốc `7748512`. `PLAN.md` và thay đổi `.gitignore` có sẵn của người dùng được giữ nguyên. Toàn bộ kiểm tra trong lượt này chạy **CPU**; chưa chạy lại Qwen/AWQ trên GPU.

**Kết luận: tuần 1 chưa đủ điều kiện nghiệm thu.** Mã của bốn phần đã ghép nhưng còn lỗi ở đường bàn giao, thiếu artifact GPU và chưa hoàn tất đọc duyệt dữ liệu. Các lỗi mã xác định được đã được sửa; notebook Kaggle chung cung cấp lượt chạy để bổ sung bằng chứng còn thiếu.

## Đối chiếu từng thành viên

| Thành viên | Đúng kế hoạch / đã có | Chưa đủ bằng chứng hoặc còn chờ |
| --- | --- | --- |
| TV1 | Ba câu hỏi nghiên cứu, bảng tài liệu và phương pháp; cùng 64 target token; prefix mask; selector theo lỗi/stratum, top 25%, seed 17/42/2026; ngân sách 65.536 token và chung phần chuẩn giữa hai hỗn hợp | Chưa có điểm Qwen thật cho pilot 20 và toàn kho 1.000 đoạn. `examples/smoke_results` chỉ là mô hình ngẫu nhiên. Phiếu đọc TV1 chưa được điền. |
| TV2 | 1.000 đoạn Wikipedia; pilot 20; nguồn/revision/ID; chia tài liệu trước tạo lỗi; nhật ký loại trùng; dev 180, test 720; 10/10 hash nguồn khớp | Trạng thái `pending_independent_review`. Hai phiếu cùng 100 cặp, mỗi loại 50, nhưng TV1 và TV2 đều có 0 quyết định; chưa phân xử/đóng băng. Có 10 cặp thiếu swap (2 dev, 8 test) đã được ghi nhận. |
| TV3 | Cấu hình Qwen chung, mã AWQ W4A16, adapter token ID, runner/progress; tài liệu báo cáo một lượt T4 trước đây | Repo không chứa checkpoint, `run_meta.json`, hash trọng số và log GPU gốc của lượt đó. Dự toán cũ bỏ sót scoring/benchmark. Cần chạy lại recipe đã sửa và bàn giao checkpoint thật. |
| TV4 | Bộ chấm log-prob A–D, prompt, nhãn token, dự đoán FP16 dev và mã benchmark; phiếu 20 câu đã điền | 19 nhãn được đánh dấu đúng, 1 nhãn `Sai` chưa có phân xử. Chưa đánh giá checkpoint TV3. Kết quả cũ lệch hash Parquet đầu vào nên chưa đủ truy vết dữ liệu để nghiệm thu. |
| Ngày 7 | Đã có các thành phần và kiểm tra CPU | Chưa có bằng chứng xuyên suốt điểm thật → chọn mẫu → AWQ → reload → sáu bảng dev. Notebook mới thực hiện và kiểm tra chuỗi này trên Kaggle. |

9 checkpoint chính và thống kê qua ba seed thuộc tuần 2–3; không tính chúng là thiếu đầu ra của tuần 1. Test vẫn khóa.

## Các lỗi đã sửa

1. **Cấu hình TV1 không thống nhất với phần đã kiểm chứng:** chuyển FP16 scoring từ eager sang SDPA; cố định cùng SHA `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`; notebook không tự lấy revision mới từ `main`.
2. **Recipe AWQ có thể bỏ tham số:** mã cũ thử loại dần trường khi API từ chối, còn `group_size`/`symmetric` chỉ được ghi log. Mã mới dùng AWQ transform và QuantizationModifier riêng, truyền rõ INT4/group/symmetry/targets/ignore; API không biểu diễn được cấu hình thì dừng. Khóa llmcompressor 0.11.0 và compressed-tensors 0.16.0.
3. **Lệch token khi bàn giao:** adapter bắt buộc cả model/tokenizer revision, method, seed, budget và tỷ lệ. `--allow-synthetic` không làm nhẹ kiểm tra dữ liệu thật; không cắt bớt manifest production bằng `--limit`. DataLoader batch 1 đưa nguyên token ID vào AWQ, không tokenize lại hay packing/padding. Hai hỗn hợp được kiểm tra cùng phần chuẩn và quota nguồn/stratum.
4. **Resume nhầm lượt:** dry-run không được coi là quantization thật. Run identity có cấu hình, dtype, attention, mã và thư viện; lượt hoàn tất phải xác minh hash checkpoint trước khi bỏ qua. Lượt thử lại lưu ở thư mục attempt riêng; không ghi đè checkpoint cũ.
5. **Reload chưa chứng minh 4-bit:** kiểm tra compressed-tensors, packed weights/scales, group/symmetry và activation không lượng tử hóa, sau đó mới kiểm tra logits/sinh. TV4 yêu cầu metadata TV3, hash, method/seed và revision khớp. Bỏ bước reload thì trạng thái là `unverified`.
6. **Đánh giá và phiếu thủ công:** xuất lại dữ liệu giữ nguyên phiếu 20 nhãn; mẫu thay đổi thì yêu cầu tên file khác. Không cắt âm thầm prompt quá dài. Resume kiểm checksum, dòng dự đoán và cấu hình thực thi; QA kiểm ánh xạ đúng item→passage. Báo cáo không được công bố trạng thái đạt từ artifact sai checksum.
7. **Benchmark/dự toán:** tham chiếu của TV3 phải là FP16 (mã cũ lấy BF16 từ cấu hình AWQ). TTFT và decode được đo trong cùng một lần generate. Notebook chung dùng bộ đo TV4 với cùng prompt cho hai mô hình. Dự toán bổ sung scoring, benchmark, overhead và 25% dự phòng; không coi quota Kaggle là một hằng số.
8. **Gói Kaggle sau merge bị thiếu thành phần:** ba bundler cũ mang toàn bộ tests nhưng thiếu module/fixture của thành viên khác. Nay dùng chung allowlist đầy đủ mã/data/tests; notebook TV4 dùng subprocess với `check=True` để dừng khi lỗi. File có checksum được bảo toàn byte khi checkout Windows.

Đối chiếu API chính thức: [AWQModifier 0.11.0](https://github.com/vllm-project/llm-compressor/blob/0.11.0/src/llmcompressor/modifiers/transform/awq/base.py) chỉ làm bước biến đổi scale; [QuantizationModifier](https://github.com/vllm-project/llm-compressor/blob/0.11.0/src/llmcompressor/modifiers/quantization/quantization/base.py) áp dụng quantization. [oneshot](https://github.com/vllm-project/llm-compressor/blob/0.11.0/src/llmcompressor/entrypoints/oneshot.py) nhận DataLoader đã dựng sẵn. Thay đổi recipe cần được xác nhận bằng lượt GPU mới; kiểm tra CPU không thay thế bước đó.

## Artifact FP16 cũ

Sáu file JSONL/CSV đã bị chuyển LF→CRLF khi checkout Windows. Chuyển lại LF **khớp đúng checksum Kaggle đã lưu**, nên đã khôi phục mà không đổi dự đoán hoặc metadata. `.gitattributes` ngăn lặp lại lỗi này.

Riêng Parquet không khớp:

- Hash đầu vào trong cả ba metadata Kaggle: `11b92ab1cde1a78449a0cdbe98c0912b4cb774a48c220669607515040bc3ea40`.
- Hash `eval/data/belebele_vie.parquet` hiện có: `d3984d1a5b2a74e187e43495a6fb9f33ddc83fa1a0556593dd75d72d4d5ac4b5`.

Chưa có bản Parquet gốc của lượt Kaggle để đối chiếu. Khác byte có thể do cách serialize, nhưng không đủ bằng chứng để tự sửa checksum trong metadata. Các bảng cũ vẫn được giữ như kết quả lịch sử: clean 129/180, strip 124/180, swap 129/178; chưa được dùng để xác nhận nghiệm thu bản sửa. Notebook chung tạo dữ liệu và chạy dự đoán trong cùng một phiên, lưu cả Parquet lẫn metadata.

## Phần phải hoàn tất trên dữ liệu thật

1. TV1 và TV2 đọc riêng hai phiếu 100 cặp, điền decision/reason/reviewed_at, phân xử bất đồng, áp dụng revise/exclude rồi ghi phiên bản dữ liệu đóng băng. Mã không tự điền thay hai người.
2. Phân xử `bele-e4963e8206d39259-2` trong phiếu 20 nhãn. Giữ nhãn nguồn theo PLAN; nếu cần loại câu hoặc chỉnh quy tắc thì ghi quyết định chung trước test. Không tự đổi đáp án benchmark.
3. Chạy [notebook nghiệm thu Kaggle](../notebooks/week1_acceptance_kaggle.ipynb), lưu ZIP kết quả. Nếu review làm thay đổi dữ liệu, chạy lại các phần bị ảnh hưởng trong thư mục mới.
4. Đối chiếu dự toán với quota thực tế trước khi chạy tuần 2. Test chỉ mở sau bước đóng băng cuối theo kế hoạch.

## Kiểm chứng cục bộ

Kết quả: **56/56 kiểm tra CPU đạt** trong workspace; giải nén ZIP ở thư mục riêng và chạy lại cũng **56/56 đạt**. Notebook chung hợp lệ theo schema nbformat và cú pháp Python. `git diff --check` không có lỗi whitespace. QA trên kết quả FP16 lịch sử đạt 81/84 kiểm tra, còn đúng ba kiểm tra hash Parquet đầu vào không đạt; đây là thiếu bằng chứng chưa được sửa bằng cách thay metadata.

Kiểm tra CPU bao gồm NLL/mask, Qwen nhỏ ngẫu nhiên, chọn mẫu, dữ liệu nguồn, adapter, resume, recipe bằng API giả lập, checkpoint bằng trọng số giả lập, evaluator và notebook/bundle. Những fixture này không được ghi là kết quả Qwen/AWQ thật.

```powershell
.venv/Scripts/python -m unittest discover -s tests -v
.venv/Scripts/python scripts/audit_week1.py
.venv/Scripts/python scripts/build_week1_bundle.py
```

`outputs/week1_audit.json` ghi những bằng chứng còn thiếu. Kiểm tra artifact FP16 cũ bằng `qa_checks.py` còn thất bại đúng ở hash đầu vào; không che lỗi bằng cách cập nhật hash cũ. Hướng dẫn chạy mới: [week1_kaggle.md](week1_kaggle.md).
