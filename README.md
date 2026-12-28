# vi-typo-calib

Lựa chọn dữ liệu hiệu chuẩn cho mô hình ngôn ngữ 4-bit dựa trên độ nhạy với lỗi gõ tiếng Việt.

[Chạy thử trên CPU](#chạy-thử-trên-cpu) · [Kết quả trên tập test](eval/results/week3/effects.csv) · [Phương pháp](PLAN.md) · [Kiểm tra kết quả đã lưu](#bàn-giao-kỹ-thuật-tuần-3)

## Giới thiệu

Khi câu hỏi bị mất dấu hoặc có hai ký tự liền nhau bị đảo chỗ, mô hình 4-bit còn chọn đúng đáp án không? Dự án dùng **Qwen2.5-1.5B-Instruct** và bộ câu hỏi đọc hiểu tiếng Việt **Belebele** để kiểm tra ảnh hưởng của cách chọn văn bản hiệu chuẩn.

Nhóm dùng 1.000 đoạn Wikipedia tiếng Việt để tính **điểm nhạy**. Với mỗi đoạn, mô hình gốc dự đoán cùng 64 token tiếp theo từ ba phiên bản của phần đầu văn bản gồm bản chuẩn, bản mất dấu và bản đảo ký tự. Điểm nhạy của từng loại lỗi là mức tăng của hàm mất mát so với bản chuẩn. Nhóm dùng điểm này để chọn dữ liệu hiệu chuẩn cho [AWQ W4A16](quant/config/awq_w4a16.json), với trọng số 4-bit và kích hoạt 16-bit.

## Mục đích

1. Đo ảnh hưởng của từng loại lỗi gõ đến câu trả lời của mô hình gốc.
2. Kiểm tra xem lượng tử hóa có làm độ chính xác giảm nhiều hơn khi câu hỏi có lỗi hay không.
3. So sánh cách chọn đoạn theo độ nhạy với cách chọn ngẫu nhiên khi giữ nguyên ngân sách và tỷ lệ lỗi.

| Bản | Dữ liệu hiệu chuẩn |
|---|---|
| **F** · FP16 | Mô hình gốc dùng làm mốc so sánh. |
| **C** · 4-bit | Chọn ngẫu nhiên văn bản chuẩn. |
| **R** · 4-bit | Chọn ngẫu nhiên 50% văn bản chuẩn, 25% mất dấu và 25% đảo ký tự, tính theo số token. |
| **S** · 4-bit | Giữ nguyên phần chuẩn và tỷ lệ phối trộn của R. Với từng loại lỗi, chọn ngẫu nhiên trong 25% đoạn có điểm nhạy cao nhất. |

Mỗi bản 4-bit dùng 65.536 token hiệu chuẩn. Ba phương pháp C, R, S chạy với ba seed 17, 42 và 2026, tạo thành [9 checkpoint](data/tv3/week3/checkpoints.csv). Trên Belebele, nhóm chỉ sửa câu hỏi và giữ nguyên đoạn đọc, các phương án cùng nhãn đúng.

## Giá trị và kết quả

**Chưa đủ bằng chứng cho thấy chọn theo độ nhạy tốt hơn chọn ngẫu nhiên.** Trên hai loại lỗi, S cao hơn R trung bình **0,05 điểm phần trăm**. Khoảng tin cậy 95% từ **−0,91 đến +1,00** bao gồm 0. Kết quả cũng chưa chứng minh hai cách chọn tương đương.

| Độ chính xác trên tập test | Câu chuẩn (711) | Mất dấu (709) | Đảo ký tự (703) |
|---|---:|---:|---:|
| F | 72,43% | 71,51% | 69,27% |
| C | 67,46% | 64,60% | 64,44% |
| R | 67,74% | 65,91% | 64,63% |
| S | 67,23% | 65,40% | 65,24% |

[Bảng độ chính xác](eval/results/week3/accuracy.csv) dùng mọi câu hợp lệ của từng điều kiện. C, R và S là trung bình ba seed. [Chỉ số chính G](eval/results/week3/effects.csv) tính chênh lệch S trừ R trước khi làm tròn, với trọng số bằng nhau cho hai lỗi và ba seed. Khoảng tin cậy dùng 5.000 lần lấy mẫu lại theo đoạn văn.

- **Phân tích lỗi.** [Bảng chuyển đáp án](eval/results/week3/paired_transitions.csv) tách các trường hợp đúng thành sai, sai thành đúng và đổi giữa hai đáp án sai. Có [96 ví dụ F đổi đáp án](data/tv2/week3/test_observations.csv) kèm nguồn và ghi chú.
- **Chi phí triển khai.** [Benchmark trên Tesla T4](eval/results/week3/benchmark.csv) ghi nhận AWQ giảm 62,74% VRAM sau khi nạp. Khi sinh 64 token, đỉnh VRAM tăng nhẹ và thời gian tới token đầu dài hơn F.
- **Khả năng kiểm chứng.** [Giao thức đánh giá](eval/qa/day14_team_decision.md), [danh sách câu hợp lệ](data/tv2/active_manifest.jsonl) và [nhật ký đối chiếu](eval/qa/cross_check_log.md) cho phép truy từng kết luận về dữ liệu và phép đo.

## Cài đặt và chạy

### Chuẩn bị môi trường

Dùng Python 3.10 trở lên. Các lệnh dưới đây chạy từ thư mục gốc dự án. Nếu đã có mã nguồn, bỏ qua hai lệnh đầu.

```sh
git clone https://github.com/nengoiladang/vi-typo-calib.git
cd vi-typo-calib
python -m venv .venv
```

Kích hoạt môi trường bằng `.\.venv\Scripts\Activate.ps1` trên PowerShell hoặc `source .venv/bin/activate` trên Bash. Sau đó cài dự án và PyTorch cho CPU.

```sh
python -m pip install -e .
python -m pip install "torch>=2.2,<3" --index-url https://download.pytorch.org/whl/cpu
```

### Chạy thử trên CPU

Ví dụ dùng 20 đoạn tự soạn và mô hình nhỏ khởi tạo ngẫu nhiên. Có thể chạy ngay sau khi cài đặt, không cần GPU, trọng số Qwen hay gói nội bộ.

```sh
python -X utf8 -m vi_typo_calib validate --input examples/candidates20.jsonl
python -X utf8 -m vi_typo_calib smoke --input examples/candidates20.jsonl --output outputs/demo/scores
python -X utf8 -m vi_typo_calib select --scores outputs/demo/scores --output outputs/demo/selections --token-budget 2048
```

Khi thành công, `outputs/demo/scores/scores.csv` có 20 dòng dữ liệu và `outputs/demo/selections/selection_summary.json` ghi `"manifest_count": 9`. Mỗi manifest liệt kê các chuỗi được chọn với ngân sách minh họa 2.048 token. Khi chạy lại, chọn thư mục đầu ra mới cho cả hai bước.

### Kiểm thử mã nguồn

Tạo thư mục `.cache/raw/` và lưu [tokenizer của Qwen](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/resolve/989aa7980e4cf806f80c7fef2b1adb7bc71aa306/tokenizer.json) tại `.cache/raw/tokenizer.json`. Có thể lấy cùng tệp từ gói nội bộ bên dưới. Bộ kiểm thử đối chiếu SHA-256 với [phiên bản đã khóa](data/tv2/version.json).

```sh
python -m pip install -r requirements-kaggle.txt matplotlib
python -X utf8 -m unittest discover -s tests -v
```

Một số bài kiểm thử tích hợp sẽ được bỏ qua nếu thiếu kết quả Kaggle trong `outputs/`.

### Bàn giao kỹ thuật tuần 3

Để **tính lại kết quả trên CPU từ các dự đoán đã lưu**, dùng môi trường đã cài các thư viện ở trên. Giải nén gói nội bộ `dist/week3_handoff.zip` vào thư mục trống, giữ nguyên `.cache/` và các ZIP con, rồi chạy từ thư mục vừa giải nén.

```sh
python -X utf8 scripts/close_week3.py --allow_test
```

Lệnh kiểm tra 30 lượt dev, 30 lượt test với 21.230 dự đoán chính, 320 dự đoán hành vi INV/DIR, benchmark và lượt chấm lại S17. Chương trình ghi lại [bảng kiểm cuối](eval/qa/week3_checks.json) và tạo các gói trong `dist/`. Bước này kiểm tra mã SHA-256 của phiên gốc nên cần đúng các tệp đã nghiệm thu.

Nếu chạy trực tiếp từ repo, cần chuẩn bị các đầu vào sau. Git bỏ qua `.cache/`, `outputs/` và `dist/`.

```text
.cache/raw/tokenizer.json
outputs/week1/                         # Kết quả Kaggle tuần 1 đã giải nén
outputs/week3/tv3/tv3_week3_test.zip
outputs/week3/tv3/tv3_week3_benchmark.zip
outputs/week3/tv4/tv4_week3_replay.zip
```

**Giữ riêng tư các gói chứa nhãn test và dự đoán từng câu.** Gói bàn giao CPU chứa dữ liệu để đối chiếu. Trọng số của chín checkpoint nằm trong Output Kaggle tuần 2.

### Chạy thí nghiệm trên Kaggle

Các lệnh đóng gói dùng môi trường CPU ở mục [Kiểm thử mã nguồn](#kiểm-thử-mã-nguồn). Thêm từng ZIP trong `dist/` vào Kaggle dưới dạng Dataset riêng tư, rồi chạy notebook tương ứng với GPU T4 và Internet. Các notebook dùng [bộ thư viện GPU](requirements-tv3-kaggle.txt) và PyTorch CUDA của Kaggle.

| Bước | Tạo đầu vào | Notebook và hướng dẫn |
|---|---|---|
| 1. Chấm điểm, chọn mẫu và thử AWQ | `python -X utf8 scripts/build_week1_bundle.py` | [Tuần 1](notebooks/week1_acceptance_kaggle.ipynb) · [Hướng dẫn](docs/week1_kaggle.md) |
| 2. Tạo 9 checkpoint và chấm dev | `python -X utf8 scripts/build_tv3_week2.py` | [Tuần 2](notebooks/tv3_week2_kaggle.ipynb) · [Hướng dẫn](docs/tv3_week2.md) |
| 3. Chấm test và đo tài nguyên | `python -X utf8 scripts/build_tv3_test.py` | [Tuần 3](notebooks/tv3_week3_test_kaggle.ipynb) · [Hướng dẫn](docs/tv3_week3.md) |
| 4. Kiểm chứng S17 trong phiên riêng | `python -X utf8 eval/scripts/build_tv4_week3.py` | [Chấm lại S17](eval/notebooks/tv4_week3_replay.ipynb) |

Bước 2 cần thư mục `outputs/week1/`. Bước 3 cần tokenizer trên máy và đủ 9 checkpoint trên Kaggle. Để chấm lại S17, gắn `dist/vi-typo-calib-tv4-week3.zip` cùng Output tuần 2 có `mixed_sensitive.seed-17/run_meta.json` và thư mục `checkpoint/` tương ứng. Giữ dự đoán gốc ở máy để đối chiếu sau khi chạy.

<details>
<summary>Đối chiếu lượt chấm lại S17 trên CPU</summary>

Giữ gói đầu vào TV3 và hai ZIP kết quả theo [hướng dẫn tuần 3](docs/tv3_week3.md). Tải `tv4_week3_replay.zip` từ Kaggle vào thư mục `Downloads` rồi chạy lệnh sau trên PowerShell từ gốc repo.

```powershell
python -X utf8 eval/scripts/tv4_week3.py --allow_test --replay "$HOME/Downloads/tv4_week3_replay.zip"
```

Nếu đã lưu ZIP ở `outputs/week3/tv4/`, bỏ `--replay` và đường dẫn. [Lượt kiểm chứng đã lưu](eval/results/week3/summary.json) khớp 2.123 đáp án và 8.492 điểm log-xác suất. Lượt này được tính riêng với 30 lượt test.

</details>

## Cấu trúc dự án

| Đường dẫn | Nội dung |
|---|---|
| [`configs/`](configs/) | Cấu hình chấm điểm, chọn mẫu, giao thức và quyết định mở test. |
| [`data/`](data/) | Kho hiệu chuẩn, dữ liệu đọc hiểu, phiếu kiểm nghĩa và kết quả theo thành viên. |
| [`vi_typo_calib/`](vi_typo_calib/) | Mã tạo lỗi, tính điểm nhạy, chọn mẫu và giao diện dòng lệnh. |
| [`quant/`](quant/) | Lượng tử hóa AWQ, nạp lại checkpoint và đo kích hoạt. |
| [`eval/`](eval/) | Bộ chấm, kiểm tra chất lượng, phân tích thống kê và [kết quả cuối](eval/results/week3/). |
| [`scripts/`](scripts/) | Chuẩn bị đầu vào, xác minh kết quả và đóng gói. |
| [`notebooks/`](notebooks/) · [`eval/notebooks/`](eval/notebooks/) | Các phiên chạy trên Kaggle và notebook kiểm chứng. |
| [`examples/`](examples/) · [`tests/`](tests/) | Dữ liệu minh họa và bộ kiểm thử tự động. |
| [`docs/`](docs/) · [`PLAN.md`](PLAN.md) | Hướng dẫn từng giai đoạn, cơ sở lý thuyết và kế hoạch thí nghiệm. |
