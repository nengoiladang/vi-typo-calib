# Typo-aware calibration data selection for 4-bit LLM quantization, evaluated on Vietnamese reading comprehension.
Lựa chọn dữ liệu hiệu chuẩn theo độ nhạy với lỗi gõ cho lượng tử hóa LLM tiếng Việt 4-bit.

## Bàn giao kỹ thuật tuần 3

[Bảng kiểm cuối](eval/qa/week3_checks.json) · [Nhật ký đối chiếu](eval/qa/cross_check_log.md) · [Kết luận theo giả thuyết](data/tv1/week3/hypotheses.csv) · [96 cặp FP16 đổi đáp án](data/tv2/week3/test_observations.csv)

**Dùng `dist/week3_handoff.zip` để tái lập trên CPU.** Gói chứa nhãn test và dự đoán nên chỉ chia sẻ nội bộ. Giải nén vào thư mục trống, giữ nguyên cả `.cache/` và các ZIP con. Trong môi trường Python của dự án có PyTorch CPU và các thư viện trong `requirements-kaggle.txt`, chạy từ thư mục vừa giải nén.

```powershell
python -X utf8 scripts/close_week3.py --allow_test
```

Khi chạy từ repo, cần `.cache/raw/tokenizer.json`, thư mục `outputs/week1/` của phiên Kaggle đã nghiệm thu và ba ZIP trong `outputs/week3/` gồm `tv3/tv3_week3_test.zip`, `tv3/tv3_week3_benchmark.zip` và `tv4/tv4_week3_replay.zip`. Lệnh trên kiểm lại đầu vào, 30 lượt dev, 30 lượt test, benchmark, CT08, INV/DIR và S17 từ tệp đã lưu. Để chạy suy luận mới, cần trọng số trên Kaggle.

| Tệp trong `dist/` | Phạm vi |
|---|---|
| `tv1_week3_dev.zip` | Điểm 1.000 đoạn, 9 manifest và phân tích dev. |
| `tv1_week3_handoff.zip` | Bổ sung kết quả test R/S, đối chiếu giả thuyết và ví dụ hai chiều. |
| `tv2_week3_handoff.zip` | Dữ liệu, nguồn, phiếu, phân xử, biến thể, TIR và các cặp đổi đáp án trên dev và test. |
| `week3_handoff.zip` | Mã và bằng chứng để chạy lại bước đối chiếu của cả nhóm trong thư mục riêng. |

Hai gói từng thành viên dùng kèm repo. Mỗi ZIP có `SHA256SUMS`. Khi tái tạo hai gói đầu vào Kaggle, [bộ đóng gói](scripts/build_tv1_week3.py) khôi phục CRLF cho 19 đường dẫn nguồn của phiên gốc và dùng LF cho phần mã còn lại. Dữ liệu khóa, log, dự đoán và ZIP tải về được kiểm theo byte gốc. Không cần đổi cấu hình Git toàn máy.

## Giao thức ngày 14

[Nhóm đã chốt phương pháp](eval/qa/day14_team_decision.md) và [cấu hình chung](configs/day14_protocol.json), gồm INV/DIR trên F, C17, R17 và S17. **Đã mở test cho phiên Kaggle tuần 3** theo [quyết định riêng](configs/week3_test.json). Dữ liệu sau phân xử và 30 lượt dev giữ nguyên.

## TV4 — tuần 3

**Đã nghiệm thu S17 trên test ngày 28/12/2026.** [Kết quả đối chiếu](eval/results/week3/summary.json) ghi nhận phiên Tesla T4 chấm mới 711 câu chuẩn, 709 câu mất dấu và 703 câu đảo ký tự. Cả 2.123 đáp án và 8.492 điểm log-xác suất khớp chính xác với TV3. Lượt kiểm chứng được giữ riêng, không tính thêm vào 30 lượt test.

[Bảng chuyển đáp án](eval/results/week3/paired_transitions.csv) · [Hiệu số và khoảng tin cậy](eval/results/week3/effects.csv) · [Độ chính xác](eval/results/week3/figures/fig1_accuracy_by_condition__test.png) · [Chênh lệch](eval/results/week3/figures/fig2_method_contrasts_ci95__test.png) · [Chi phí](eval/results/week3/figures/fig3_cost_and_resources__dev.png).

### Tái lập phiên S17 trên Kaggle khi cần

1. Import [notebook TV4](eval/notebooks/tv4_week3_replay.ipynb) vào **phiên mới, riêng tư**, bật Internet và GPU T4.
2. Tạo Dataset riêng tư từ `dist/vi-typo-calib-tv4-week3.zip`, rồi **Add Input**. Notebook nhận ZIP gốc hoặc thư mục đã giải nén. Gói có nhãn test và mã chấm. Dự đoán TV3 được giữ ở máy để so sau.
3. Gắn **Output TV3 tuần 2** chứa `mixed_sensitive.seed-17/run_meta.json` và `mixed_sensitive.seed-17/checkpoint/`, gồm tokenizer và trọng số. Chỉ cần S17. ZIP báo cáo và hai ZIP tuần 3 đều thiếu trọng số.
4. Chọn **Save Version → Save & Run All**. Lần kiểm chứng mất 972,398 giây chấm, chưa gồm cài đặt và nạp mô hình. Tải `tv4_week3_replay.zip` từ Output. Nếu bị ngắt, bắt đầu lại trong phiên mới.

### Đối chiếu trên CPU

Từ thư mục gốc dự án, giữ ba ZIP gốc TV3 ở đúng vị trí trong [hướng dẫn TV3](docs/tv3_week3.md) và tokenizer tại `.cache/raw/tokenizer.json`. Dùng Python của dự án có matplotlib. Lệnh sau nhận ZIP Kaggle, kiểm lại điểm và đóng gói bằng chứng.

```powershell
python -X utf8 eval/scripts/tv4_week3.py --allow_test --replay "$HOME/Downloads/tv4_week3_replay.zip"
```

Để kiểm lại từ bản đã lưu ở `outputs/week3/tv4/tv4_week3_replay.zip`, bỏ `--replay` và đường dẫn. Trạng thái `replay.status` chỉ đạt `verified` khi kết quả đến từ lượt chấm mới, đủ ID đúng thứ tự, không đổi đáp án và sai lệch tuyệt đối lớn nhất của điểm log-xác suất không vượt 0,01.

Gói riêng tư `dist/tv4_week3_handoff.zip` chứa kết quả chấm lại ở `test/tv4_week3_replay.zip` cùng hai ZIP TV3 gốc. Mở `outputs/week3/tv3/tv3_week3_test.zip` bên trong để lấy dự đoán từng câu ở `per_item/`. Bảng 14.120 cặp ở `test/pairs__test.csv`. Các cột tỷ lệ ở [bảng ghép cặp](eval/results/week3/paired_transitions.csv) dùng thang 0–1. Bảng hiệu số ghi đơn vị ở cột `unit`, trong đó `pp` là điểm phần trăm. Để tạo lại Input TV4 trong cùng bản mã, chạy `python -X utf8 eval/scripts/build_tv4_week3.py`.

## TV3 — tuần 3

[Notebook test và benchmark](notebooks/tv3_week3_test_kaggle.ipynb) · [Cách chạy và kiểm tra kết quả](docs/tv3_week3.md) · [Chín checkpoint](data/tv3/week3/checkpoints.csv)

**Đã nghiệm thu 30 lượt test, 21.230 dự đoán chính và 320 dự đoán INV/DIR.** [Kết quả kiểm tra](data/tv3/week3/results.json) đạt 732/732 mục. G = +0,05 điểm phần trăm, khoảng tin cậy 95% từ −0,91 đến +1,00. [Benchmark trên T4](data/tv3/week3/benchmark.csv) cho thấy AWQ giảm 62,74% bộ nhớ sau nạp, đỉnh khi sinh tăng nhẹ và thời gian tới token đầu dài hơn.

Chạy `python -X utf8 scripts/build_tv3_handoff.py` để kiểm lại hai ZIP gốc và tạo `dist/tv3_week3_handoff.zip`. Giữ gói riêng tư. Trọng số của 9 checkpoint vẫn nằm trong **Output TV3 tuần 2 trên Kaggle**. Khi cần tạo lại đầu vào Kaggle, chạy `python -X utf8 scripts/build_tv3_test.py`.

[Notebook chỉ đo dev](notebooks/tv3_week3_kaggle.ipynb) dùng ZIP riêng do `python -X utf8 scripts/build_tv3_week3.py` tạo. Có thể bỏ qua nếu đã chạy cả hai phần trong notebook test.

## TV2 — tuần 3

**Đã đối chiếu test.** [Tổng hợp test](data/tv2/week3/test_summary.json) và [ghi chú kiểm nghĩa](data/tv2/week3/test_observations.csv) bổ sung cho bản dev bên dưới. F đổi đáp án ở 50/709 cặp mất dấu và 46/703 cặp đảo ký tự. Trong đó 23 và 2 cặp tương ứng giữ nguyên số token câu hỏi. Các ghi chú sau test không thay đổi tập đánh giá.

[Phân tích lỗi tiếng Việt](docs/tv2_week3.md) · [Slide 4–5](docs/tv2_slides_4_5.pptx) · [Các cặp đổi đáp án trên dev](data/tv2/week3/changes.csv)

FP16 đổi đáp án ở 12/177 cặp mất dấu và 13/175 cặp đảo ký tự. Chạy `python -X utf8 scripts/tv2_week3.py` để tạo lại lỗi, đếm token riêng cho câu hỏi và đối chiếu 3.520 dòng với TV4. Kết quả nằm trong `outputs/week3/tv2/dev/`.

## TV3 — tuần 2

[Notebook Kaggle](notebooks/tv3_week2_kaggle.ipynb) · [Hướng dẫn và tiêu chí nghiệm thu](docs/tv3_week2.md)

TV3 đã chạy 9 checkpoint chính trên Tesla T4, nạp lại từng bản và đo CT08. TV4 xác minh [30 lượt dev](eval/qa/week2_run_quality.md) và [5.290 dự đoán](eval/results/current/per_item/). [Phân tích ghép cặp](docs/tv4_week2.md) cho G = +0,19 điểm phần trăm, CI 95% [−1,94, +2,32]. Test được giữ khóa trong tuần 2.

**TV4 đã hoàn thành tuần 2.** [Kiểm chứng độc lập S17](docs/tv4_week2.md#kiem-chung) khớp 56/56 đáp án và 224/224 điểm log-xác suất. [Biên bản kỹ thuật](eval/qa/day14_protocol_freeze.md) đạt 6/6 mục. Có thể chuẩn bị tuần 3.

## TV2 — tuần 2

[Dữ liệu đã khóa](docs/tv2_week2.md) gồm 177 câu dev và 711 câu test chuẩn, [352 cặp TIR dev](data/tv2/week2/dev_tir.csv) và [80 đầu vào phụ](data/tv2/week2/behavioral_inputs.jsonl). Hai phiếu dùng chung nguồn đánh giá và trùng 90/100 quyết định. Sau khi phân xử 10 bất đồng, kết quả cuối là 87 cặp giữ, 13 cặp loại.

Chạy `python -X utf8 scripts/tv2_week2.py --handoff outputs/week1` để kiểm lại dữ liệu, tạo bảng dev và ghép bộ câu phụ. Kết quả ở `outputs/week2/tv2/`.

## TV1 — tuần 2

[Báo cáo và biên bản phương pháp](docs/tv1_week2.md) tổng hợp kiểm tra 9 manifest, tương quan TIR với điểm nhạy, CT04–06 và dự toán CT08. Có [5 nhóm câu phụ cho TV2](data/tv1/behavioral.jsonl) và [cấu hình trước test](configs/tv1_week2.json). Sau phân xử của TV2, nhóm đã đối chiếu [R/S ở đủ ba seed](eval/results/current/rs_dev.json).

Sau khi giải nén kết quả Kaggle tuần 1 vào `outputs/week1/`, chạy `python scripts/tv1_week2.py --bundle dist/tv1_week2.zip` trên CPU. Để chỉ đối chiếu hai phiếu, chạy `python scripts/tv1_week2.py --reviews-only`.

## Kết quả Kaggle tuần 1 — 15/12/2026

**Vòng chạy kỹ thuật đã đạt.** Đã xác minh bảng điểm Qwen của 1.000 đoạn, 9 manifest, một checkpoint AWQ thử và 6 lượt chấm dev. [Bản khóa tạm và kết quả sau lọc](docs/week1_review.md) đã xử lý nhãn dev bị đánh dấu sai. Phiếu thứ nhất đã có đủ 100 quyết định. Xem [bản lưu nguyên kết quả](notebooks/archive/week1_acceptance_kaggle_20261215.ipynb) và cập nhật TV2 tuần 2 ở trên. Test vẫn khóa. Xem [lượt Kaggle gốc và chi phí GPU](docs/week1_kaggle_results.md).

Chạy phần GPU bằng [notebook nghiệm thu chung trên Kaggle](notebooks/week1_acceptance_kaggle.ipynb), theo [hướng dẫn](docs/week1_kaggle.md). Máy cá nhân chỉ chạy kiểm tra CPU.

## TV1 — tuần 1

- [Ba câu hỏi nghiên cứu, nghiên cứu liên quan và phương pháp](docs/tv1_week1.md)
- [Hợp đồng dữ liệu TV2 → TV1 → TV3](docs/data_contract.md)
- [Notebook Kaggle](notebooks/tv1_week1_kaggle.ipynb) và [hướng dẫn](docs/kaggle.md)
- [Kết quả kiểm tra](docs/verification.md)

Đã chạy Qwen FP16 trên 20 đoạn thử và toàn bộ 1.000 đoạn Wikipedia. Điểm và 9 manifest nằm trong `scoring/` và `selections/` của ZIP kết quả Kaggle. Ví dụ đi kèm trong `examples/` dùng văn bản tự soạn, tokenizer ký tự và mô hình nhỏ ngẫu nhiên, được đánh dấu `synthetic_run=true`.

## TV2 — tuần 1

Dùng [20 đoạn Wikipedia](data/tv2/pilot20.jsonl) để chạy thử trước khi chấm [kho 1.000 đoạn](data/tv2/candidates.jsonl).
Belebele có 180 câu dev và 720 câu test gốc. Sau lọc tuần 2 còn 177 câu dev và 711 câu test. Dùng [manifest theo điều kiện](data/tv2/active_manifest.jsonl) và [hướng dẫn dữ liệu](docs/tv2_week1.md).

## TV3 — tuần 1

- [Môi trường, AWQ, checkpoint và runner](docs/tv3_week1.md)
- [Cấu hình lượng tử hóa](quant/config/awq_w4a16.json)
- [Bàn giao và nghiệm thu chung trên Kaggle](docs/week1_kaggle.md)

## TV4 — tuần 1 & tuần 2

- [Bàn giao tuần 1, kết quả FP16 trên dev và benchmark](docs/tv4_week1.md)
- [Bàn giao tuần 2: kiểm tra 30 lượt chạy, cluster bootstrap, biểu đồ thử và cổng ngày 14](docs/tv4_week2.md)
- [Hướng dẫn chạy và cấu trúc bộ chấm](eval/README.md)
- [Checklist nghiệm thu ngày 7](eval/qa/week1_acceptance.md), [bảng kiểm tuần 2](eval/qa/week2_run_quality.md), [cổng ngày 14](eval/qa/day14_protocol_freeze.md) và [nhật ký kiểm tra chéo](eval/qa/cross_check_log.md)

## Tái lập tuần 1 trên Kaggle

1. Chạy `python scripts/build_week1_bundle.py` để tạo `dist/vi-typo-calib-week1.zip` gồm mã TV1–TV4 và dữ liệu TV2.
2. Import `notebooks/week1_acceptance_kaggle.ipynb`; thêm ZIP trên dưới dạng Kaggle Dataset.
3. Bật GPU và Internet; chạy các ô theo thứ tự. Notebook dừng khi có bước kiểm tra thất bại.
4. Tải `week1_acceptance_outputs.zip`, gồm điểm, manifest, checkpoint thử, dự đoán dev, môi trường và báo cáo còn thiếu gì.

Notebook chung tuần 1 tạo một checkpoint thử. Nhóm giữ riêng kết quả này với chín checkpoint chính của tuần 2.

## Chạy cục bộ

Python >=3.10 và PyTorch **CPU** cho kiểm tra cục bộ. `requirements-kaggle.txt` cung cấp các phụ thuộc cho toàn bộ bộ kiểm tra; `requirements-tv3-kaggle.txt` thêm backend AWQ để dùng trên Kaggle.

```bash
python -m pip install -e ".[model]"
python -m pip install -r requirements-kaggle.txt
python -m unittest discover -s tests -v
python -m vi_typo_calib validate --input examples/candidates20.jsonl
python -m vi_typo_calib smoke --input examples/candidates20.jsonl --output outputs/smoke20
python -m vi_typo_calib select --scores outputs/smoke20 --output outputs/smoke-selections --token-budget 2048
```

Smoke dùng **2.048 token minh họa**, không phải ngân sách thí nghiệm thật. Hai lệnh sau chỉ chạy **trên Kaggle GPU**, dùng revision đã chốt chung:

```bash
python -m vi_typo_calib score --input data/tv2/candidates.jsonl --exclude-documents data/tv2/exclude_documents.json --revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 --output outputs/qwen-scores --device cuda:0
python -m vi_typo_calib select --scores outputs/qwen-scores --output outputs/calibration-manifests
```

Revision nằm trong cấu hình, không tự lấy nhánh `main` mới nhất. Dùng `data/tv2/pilot20.jsonl` và thư mục riêng cho pilot. Thêm `--resume` để tiếp tục cùng lượt chạy; thay dữ liệu/cấu hình/runtime thì dùng thư mục mới.

## Đầu ra và bất biến

`scores.csv` có ba loss và hai điểm nhạy cho mỗi ID. `scores.jsonl` lưu token IDs/checksum; `run.json` lưu model revision, cấu hình, dữ liệu, runtime và chi phí. Selector chỉ nhận lượt chấm hoàn tất và nguyên vẹn.

Mỗi manifest thật có 65.536 token hữu ích, chuỗi dài tối đa 512; hai hỗn hợp cùng tỷ lệ 50/25/25 và cùng phần chuẩn. Nhóm nhạy lấy top 25% riêng từng lỗi/stratum rồi chọn theo seed. Thiếu dữ liệu gây lỗi, không tự lặp mẫu hoặc đổi tỷ lệ. Chuyển nguyên `token_ids` cho TV3 để tránh lệch token khi tokenize lại.
