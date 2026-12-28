# TV3 tuần 3 · Chấm test và đo tài nguyên trên Kaggle

**Đã nghiệm thu kết quả TV3 ngày 28/12/2026.** Sau [quyết định mở test](../configs/week3_test.json), phiên Kaggle đã hoàn thành đến S2026. Đủ **30 lượt, 21.230 dự đoán chính, 320 dự đoán INV/DIR và 4 bản benchmark**. Cả 732 kiểm tra đều đạt. Các bước dưới đây cho phép kiểm lại từ hai ZIP đã tải về mà không cần chạy thêm GPU.

## Kết quả test

[Biên bản kiểm tra](../data/tv3/week3/results.json) ghi mã SHA-256 của gói đầu vào và hai ZIP kết quả. Đã đối chiếu mã thực thi của 30 lượt, thông tin của [9 checkpoint](../data/tv3/week3/checkpoints.csv) và thứ tự ID. Không có câu bị cắt. Khi tính lại trên CPU, bảng 14.120 cặp, hai tệp bootstrap, [bảng thời gian](../data/tv3/week3/inference.csv) và [bảng INV/DIR](../data/tv3/week3/behavioral.csv) trùng từng byte với bản Kaggle. Báo cáo QA chỉ khác đường dẫn thư mục dự đoán.

| Độ chính xác | Câu chuẩn (711) | Mất dấu (709) | Đảo ký tự (703) |
|---|---:|---:|---:|
| F · FP16 | 72,43% | 71,51% | 69,27% |
| C · AWQ, mẫu chuẩn ngẫu nhiên | 67,46% | 64,60% | 64,44% |
| R · AWQ, mẫu hỗn hợp ngẫu nhiên | 67,74% | 65,91% | 64,63% |
| S · AWQ, mẫu hỗn hợp theo độ nhạy | 67,23% | 65,40% | 65,24% |

F chạy một lần mỗi điều kiện. C, R, S lấy trung bình ba seed. Mỗi cột dùng toàn bộ ID hợp lệ của điều kiện đó. Có 701 ID chung cho cả ba điều kiện.

**G = +0,05 điểm phần trăm**, khoảng tin cậy 95% từ **−0,91 đến +1,00** điểm phần trăm. G lấy trung bình chênh lệch S trừ R trên hai loại lỗi và ba seed. S thấp hơn R 0,52 điểm khi mất dấu và cao hơn 0,62 điểm khi đảo ký tự. Theo thứ tự seed 17, 42, 2026, G lần lượt là +0,92, −1,20 và +0,43 điểm phần trăm, độ lệch chuẩn mẫu 1,11 điểm. Bootstrap ghép cặp lấy mẫu lại theo 389 đoạn, 5.000 lần với seed 2026. Khoảng tin cậy chứa 0 nên chưa đủ bằng chứng kết luận S tốt hơn R.

## Tốc độ và bộ nhớ trên Tesla T4

[Kết quả benchmark](../data/tv3/week3/benchmark.csv) dùng cùng một GPU vật lý cho bốn bản, cùng 20 prompt dev và Transformers với SDPA. Mỗi bản sinh 3.840 token trong chế độ ép đủ 64 token và 120 token khi tự dừng. Bảng dưới lấy tốc độ và đỉnh VRAM ở chế độ 64 token. VRAM tính bằng MiB đã cấp phát.

| Bản | Dtype khi nạp | Nạp (giây) | Sau nạp (MiB) | Đỉnh khi sinh (MiB) | Token đầu (ms) | Sau token đầu (token/giây) |
|---|---|---:|---:|---:|---:|---:|
| F | FP16 | 29,55 | 2.945,28 | 3.018,81 | 67,58 | 17,17 |
| C17 | BF16 | 17,34 | 1.097,27 | 3.038,44 | 350,10 | 15,61 |
| R17 | BF16 | 18,22 | 1.097,27 | 3.038,44 | 350,81 | 15,85 |
| S17 | BF16 | 18,54 | 1.097,27 | 3.038,44 | 350,48 | 15,70 |

AWQ W4A16 giảm **62,74% VRAM sau nạp**. Khi sinh, đỉnh cấp phát tăng 19,63 MiB và thời gian tới token đầu dài gấp khoảng 5,2 lần F. Tốc độ sau token đầu cũng thấp hơn F. Kết luận giới hạn ở T4, batch 1, PyTorch 2.11.0+cu130, CUDA 13.0, Transformers 4.57.1 và compressed-tensors 0.16.0 trong phiên này.

### Chi phí và lần chạy tiếp

- Kaggle ghi nhận hai phiên test trên hai T4. Lượt F câu chuẩn bị ngắt sau 672 câu. Lần chạy tiếp dùng lại 672 dự đoán hợp lệ và chấm 39 câu cuối trong 3,614 giây. Đủ 711 ID riêng biệt. Log nằm ở `logs/F.clean.log` trong ZIP test.
- 30 lượt ghi **9.309,842 giây** chấm 20.558 dự đoán có thời gian. Thiếu thời gian và đỉnh bộ nhớ của phần đã chạy trước khi ngắt. Phần INV/DIR ghi thêm 63,857 giây.
- 34 tiến trình test hoàn tất mất **9.949,119 giây** kể cả khởi tạo và nạp mô hình. Số này đã bao gồm thời gian chấm nêu trên. Phần benchmark đo được 1.009,160 giây sinh đủ 64 token và 81,614 giây sinh tự dừng, chưa tính nạp và khởi động. Các mốc này chưa đủ để tính tổng quota Kaggle đã tiêu thụ.

## Bàn giao riêng cho TV4

Giữ gói đầu vào tại `dist/vi-typo-calib-tv3-week3-test.zip` và hai ZIP gốc tại `outputs/week3/tv3/`. Từ thư mục gốc dự án, chạy lệnh sau để kiểm tra cả hai phần, tính lại thống kê và tạo gói bàn giao.

```powershell
python -X utf8 scripts/build_tv3_handoff.py
```

[Bộ kiểm tra](../scripts/build_tv3_handoff.py) tạo `dist/tv3_week3_handoff.zip` kèm `SHA256SUMS`. Gói có hai ZIP kết quả nguyên bản, gói đầu vào đã dùng, notebook, quyết định mở test, bảng chi phí, danh sách checkpoint và ví dụ dev. ZIP test giữ dự đoán từng câu, thống kê, tiến độ và log. ZIP benchmark giữ số đo từng prompt. Cả hai có `packages.txt`. Giữ riêng tư vì có nhãn test.

**Trọng số** vẫn nằm trong Output Kaggle tuần 2, tổng 13,62 GiB. Giữ Output đó để TV4 nạp lại một checkpoint độc lập theo kế hoạch ngày 18. Bước kiểm lại trên CPU ở đây chỉ sử dụng dự đoán đã lưu.

## Tái lập phiên Kaggle khi cần

1. Import [tv3_week3_test_kaggle.ipynb](../notebooks/tv3_week3_test_kaggle.ipynb) vào Kaggle. Chọn **GPU T4**, bật **Internet** và giữ notebook riêng tư.
2. Tạo Dataset **riêng tư** từ `dist/vi-typo-calib-tv3-week3-test.zip`, rồi **Add Input**. Gói có câu hỏi, nhãn test, bộ INV/DIR, tokenizer, mã và cấu hình. Chỉ gắn một bản ZIP hoặc thư mục đã giải nén.
3. Gắn thêm **Output đầy đủ của TV3 tuần 2**, gồm 9 thư mục có `run_meta.json`, trọng số và tokenizer. Bản `tv3_week2_reports.zip` thiếu trọng số. Bộ chạy dò theo mã lượt, kể cả R42 ở `attempt-2/`. Nếu gắn nhiều nguồn, đặt `WEIGHTS` thành đường dẫn thư mục `tv3_week2` cần dùng.
4. Giữ `UNTIL = "S2026"` và `RUN_BENCHMARK = True` để chạy hết. Chọn **Save Version → Save & Run All**. Nếu đã đo đủ bốn bản dev và lưu ZIP benchmark, có thể đặt `RUN_BENCHMARK = False`.
5. Giữ riêng tư Output. Tải **`tv3_week3_test.zip`** và **`tv3_week3_benchmark.zip`** về `outputs/week3/tv3/`. Các tệp có hậu tố seed là bản dự phòng trước khi tổng hợp cuối.

| Mốc | Bản chạy thêm | Lượt test tích lũy | Dự đoán chính | ZIP dự phòng |
|---|---|---:|---:|---|
| S17 | F, C17, R17, S17 | 12 | 8.492 | `tv3_week3_test_S17.zip` |
| S42 | C42, R42, S42 | 21 | 14.861 | `tv3_week3_test_S42.zip` |
| S2026 | C2026, R2026, S2026 | 30 | 21.230 | `tv3_week3_test_S2026.zip` |

Mỗi mô hình có 711 câu chuẩn, 709 cặp mất dấu và 703 cặp đảo ký tự. Giao ba điều kiện là 701 ID. F chỉ chấm một lần cho mỗi điều kiện. F và ba bản seed 17 chấm thêm 80 đầu vào mỗi bản. `behavioral.csv` đếm số nhóm đúng đồng thời trên từng cặp INV/DIR trong 20 nhóm. 320 dự đoán này nằm ngoài G.

[Bộ chạy test](../quant/week3_eval.py) dùng [cấu hình tuần 3](../eval/src/week3_protocol.py) đã đối chiếu với [giao thức gốc](../configs/day14_protocol.json). Tệp `eval/config/eval_test.yaml` trong ZIP có `active_split: test` và `allow_test_eval: true`. Notebook truyền cờ `--allow_test` khi gọi bộ chấm. Bản dev và bản phát hành TV2 giữ nguyên trạng thái tại ngày khóa để tái lập kết quả trước đó. Khi chuyển sang phần benchmark, thông báo khóa test chỉ áp dụng cho tiến trình đo dev.

### Khôi phục hoặc chia phiên

- Trong cùng phiên, xem `tv3_week3_test/progress.json` và `logs/<mã>.<điều kiện>.log`. Chạy lại ô 3 để bỏ qua các lượt đã kiểm SHA-256 và tiếp tục từ batch đã ghi. Lượt INV/DIR dở sẽ được chấm lại cho mô hình tương ứng.
- Muốn chia phiên, chạy đến S17 hoặc S42 trước, lưu phiên, gắn cả thư mục Output đó làm Input của phiên sau. Đặt `PREVIOUS` đến thư mục `tv3_week3_test` chứa `progress.json`, rồi tăng `UNTIL`. Giữ nguyên phiên bản ZIP, thư viện, loại GPU và đường dẫn gắn trọng số. Khi phiên bị hủy trước lúc lưu, chỉ khôi phục được phần Kaggle còn giữ.
- Nếu chỉ phần benchmark lỗi, giữ ZIP test. Có thể chạy riêng phần đo dev bằng notebook ở dưới.

### Đối chiếu sau khi tải về

Từ thư mục gốc dự án, chạy hai lệnh sau.

```powershell
python -X utf8 scripts/build_tv3_test.py --verify-zip outputs/week3/tv3/tv3_week3_test.zip
python -X utf8 scripts/build_tv3_week3.py --verify-zip outputs/week3/tv3/tv3_week3_benchmark.zip
```

Lệnh đầu xác minh cấu hình, mã tệp, ID, nhãn, log-xác suất, dự đoán, số câu và checkpoint. Kết quả lưu riêng trong `outputs/week3/tv3/verified_test/<16 ký tự đầu SHA-256>/`. Bàn giao cho TV4 thư mục đã xác minh cùng ZIP nguyên gốc để giữ log, môi trường, thời gian chạy và thông tin khôi phục. Cột `elapsed_seconds` của lượt khôi phục chỉ đo phần chạy tiếp, còn `progress.json` lưu thời gian từng lần gọi đã kết thúc.

Ở mốc S2026, bộ kiểm tra tính lại `stats/pairs__test.csv` và `stats/bootstrap__test.csv`. TIR chỉ tính token của câu hỏi. Đã chạy đối chiếu bằng mã TV1 và TV2 trên cùng thư mục với `--split test --allow_test --results <thư-mục-đã-xác-minh>/per_item`. TV2 nhận thêm `--stats <thư-mục-đã-xác-minh>/stats`.

## Chỉ đo benchmark dev

Phần này dùng khi cần đo riêng. Nếu đã chạy trọn phiên và có ZIP benchmark thì bỏ qua.

1. Import [tv3_week3_kaggle.ipynb](../notebooks/tv3_week3_kaggle.ipynb). Giữ notebook, Dataset và Output riêng tư. Chọn GPU T4 và bật Internet để cài thư viện và tải F.
2. Tạo Dataset từ `dist/vi-typo-calib-tv3-week3.zip`, rồi chọn **Add Input**. Notebook nhận cả ZIP gốc và thư mục do Kaggle giải nén.
3. Dùng **Add Input** lần nữa để gắn **Output gốc của notebook TV3 tuần 2**. Cần các thư mục `clean_random.seed-17`, `mixed_random.seed-17`, `mixed_sensitive.seed-17`, mỗi thư mục có `run_meta.json` và toàn bộ `checkpoint/`. File `tv3_week2_reports.zip` chỉ có log. Nếu đã gắn nhiều bản, chỉ định đường dẫn ở `BUNDLE` và `WEIGHTS` trong ô đầu.
4. Chọn **Save Version → Save & Run All**. Dự toán phần đo khoảng 20 phút theo pilot, cộng thời gian cài đặt và tải mô hình. Các tiến trình dùng lần lượt `cuda:0`. Giữ Output cho đến khi đối chiếu xong.
5. Tải **`tv3_week3_benchmark.zip`** từ Output vào thư mục `outputs/week3/tv3/` của dự án. Tại thư mục gốc, chạy lệnh dưới đây trong môi trường Python của nhóm.

```powershell
python -X utf8 scripts/build_tv3_week3.py --verify-zip outputs/week3/tv3/tv3_week3_benchmark.zip
```

Lệnh kiểm lại từng mẫu đo, số token, thông tin GPU, mã checkpoint, kết quả minh họa và bảng tổng hợp. Khi đạt, bốn tệp `bench__*.json`, bảng `benchmark.csv` và tiến độ nằm trong `outputs/week3/tv3/verified/<16 ký tự đầu SHA-256>/`. Bàn giao thư mục này cùng ZIP gốc cho TV4. Giữ riêng các tệp đo cũ trong `eval/results/bench/`.

## Phép đo và tiêu chí nghiệm thu

- **Mô hình.** F dùng Qwen2.5-1.5B-Instruct FP16 tại revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`. C17, R17 và S17 dùng lại checkpoint AWQ W4A16, nhóm 128, đối xứng, bỏ qua `lm_head`. [Bộ nạp](../eval/src/run_eval.py) kiểm định dạng trọng số đóng gói, scale và SHA-256 từng tệp. Ghi dtype thực tế, cấu hình compressed-tensors, phiên bản thư viện và thiết bị. Cả bốn dùng Transformers và SDPA. Khác biệt dtype và cách nạp trọng số cũng có thể ảnh hưởng thời gian.
- **Cùng đầu vào.** [Bộ đóng gói](../scripts/build_tv3_week3.py) lấy 20 câu chuẩn đầu tiên theo ID từ bản dev sau lọc. Tổng 5.345 token, mỗi prompt từ 173 đến 362 token. ID `bele-06c09c461e5cb423-2` của [lượt F cũ](../eval/results/bench/bench__fp16.json) đã bị loại. Thay vào vị trí cuối theo thứ tự là `bele-1bd1322e178e46a9-2`. Đo lại F trong phiên mới. Kiểm toàn bộ ID token trước khi đo mỗi bản.
- **Đo độc lập.** [Bộ chạy](../quant/week3.py) tạo tiến trình riêng cho từng mô hình trên cùng GPU. Dùng [bộ đo TV4](../eval/src/bench.py) với batch 1, không lấy mẫu, có KV cache. Mỗi chế độ khởi động 3 prompt, đặt lại đỉnh VRAM, đo 3 lượt × 20 prompt. `natural` tự dừng, tối đa 16 token. `forced` sinh đúng 64 token, tổng 3.840 token được tính giờ mỗi mô hình. Cả bốn bản phải cùng GPU, môi trường, prompt và phiên bản mã.
- **Cách đọc bảng.** `benchmark.csv` dùng `forced` để so tốc độ. TTFT tính từ lúc bắt đầu gọi sinh đến khi có logits đầu tiên sau đồng bộ CUDA. Tốc độ sau token đầu của mỗi câu bằng (số token sinh − 1) / (tổng giây − TTFT tính theo giây). Lấy trung bình các câu rồi trung bình ba lượt. JSON giữ từng mẫu và số token thực tế của hai chế độ. `after_load_mib` là bộ nhớ PyTorch đã cấp sau nạp. Hai cột đỉnh ghi bộ nhớ đã cấp và bộ nhớ dự trữ khi sinh, đơn vị MiB. Thời gian nạp gồm kiểm tệp, tokenizer và tải mô hình nếu chưa có cache.
- **Bằng chứng.** ZIP có bốn JSON, bốn log, `benchmark.csv`, `progress.json`, `packages.txt`, mã kiểm tra gói đầu vào, danh sách prompt, chi phí cũ và ví dụ dev. Dữ liệu mô phỏng chỉ dùng trong kiểm thử CPU.

## Nếu phiên đo dev bị gián đoạn

- Trong cùng phiên, xem `/kaggle/working/tv3_week3/progress.json` và log tương ứng, ví dụ `C17.log`. Sửa lỗi gắn Input hoặc giải phóng GPU rồi chạy lại ô đo. Mô hình đang dở được đo lại từ đầu. Mô hình đã hoàn tất chỉ được dùng lại khi qua kiểm tra.
- Nếu đổi GPU, gói mã hoặc môi trường, bắt đầu lại cả bốn mô hình trong phiên mới. Có thể đặt `OUT` thành thư mục mới còn trống. Tên ZIP sẽ theo tên thư mục, kèm đuôi `_benchmark.zip`. Không ghép các lượt từ hai GPU.
- Khi thiếu trọng số hoặc sai SHA-256, gắn lại Output đã dùng để chấm dev. Đối chiếu [đường dẫn và mã từng bản](../data/tv3/week3/checkpoints.csv). Bản R42 nằm dưới `attempt-2/checkpoint`. Nếu chỉ có ZIP báo cáo, cần khôi phục Output gốc trước khi đo.

## Chi phí tuần 1–2 và dự toán trước khi chạy

[Bảng chi phí](../data/tv3/week3/costs.json) dùng [log lượng tử hóa](../eval/results/current/progress_manifest.json), [thời gian chấm kho](../eval/results/current/tv1_score_run.json), [thời gian chọn mẫu](../data/tv3/week3/selection_summary.json) và [CT08](../eval/results/current/ct08_all.json). Đã đối chiếu 9 mã lượt khác nhau, 81 mã tệp trong [biên bản nạp lại](../eval/results/reload_check/checkpoint_audit.json) và 5.290 dự đoán dev thuộc 30 lượt. Việc kiểm tra trực tiếp các tệp trọng số seed 17 diễn ra khi chạy trên Kaggle.

| Hạng mục tuần 1–2 | Kết quả đã ghi |
|---|---:|
| Chấm điểm 1.000 đoạn, dùng chung | 344,31 giây |
| Chọn mẫu cho 9 manifest, dùng chung | 0,60 giây |
| AWQ, tổng 589.824 token | 6,09 giờ |
| Thời gian ngoài AWQ của 9 lượt, đã gồm nạp lại | 5,24 phút |
| Chấm 4.761 dự đoán AWQ dev, dùng lại 529 dự đoán F | 37,23 phút |
| CT08 trên dev | 104,89 giây |
| Đỉnh VRAM khi AWQ / khi nạp lại | 5.101,6 / 4.661,1 MiB |
| Tổng dung lượng 9 checkpoint | 13,62 GiB |

Dự toán trước khi chạy là 3,93 giờ, gồm benchmark và 25% dự phòng. Các trường `locked` và `pending_gpu` trong `costs.json` được giữ nguyên theo gói đầu vào. Số đo tuần 3 nằm trong [results.json](../data/tv3/week3/results.json).

## Minh họa khi thuyết trình

Với [câu về lốc xoáy](../data/tv3/week3/demo_dev.csv) trên dev, D là “Sau khi chạm đất”, C là “Khi hình phễu xổ ra từ các đám mây giông”. Cả **12/12 dự đoán** chấm trực tiếp trên Kaggle với batch 1 khớp dự đoán dev tuần 2 với batch 8.

| Cụm trong câu hỏi | Nhãn | F | C17 | R17 | S17 |
|---|---|---|---|---|---|
| trở thành lốc xoáy | D | D | C | C | C |
| tro thành lốc xoáy | D | C | C | C | C |
| trở thành lốc oxáy | D | D | C | C | C |

Ở câu này F thay đổi lựa chọn khi mất dấu. Ba bản AWQ cùng giữ lựa chọn sai. Ví dụ cho thấy giữ nguyên đáp án vẫn có thể trả lời sai.

## Tạo lại gói

```powershell
python -X utf8 scripts/build_tv3_test.py
python -X utf8 scripts/build_tv3_week3.py
python -X utf8 -m unittest discover -s tests -p "test_tv3_week3*.py" -v
```

Lệnh đầu tạo gói test và benchmark. Lệnh thứ hai tạo gói chỉ đo dev. Cả hai nằm trong `dist/`. Khi tạo gói test, cần tokenizer của nhóm tại `.cache/raw/tokenizer.json`. Nếu thiếu, dùng lệnh tải có kiểm tra SHA-256 trong [hướng dẫn TV2](tv2_week3.md#tái-lập-trên-cpu). Trọng số AWQ chỉ cần trên Kaggle.
