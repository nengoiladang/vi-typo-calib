# TV3 · Chạy AWQ trên Kaggle và bàn giao tuần 2

**Kết quả Kaggle đã đối chiếu** · 9/9 checkpoint đúng manifest, mỗi bản dùng 65.536 token. [Nhật ký tiến độ](../eval/results/current/progress_manifest.json) ghi đủ 30 lượt dev, có ba lượt F kế thừa tuần 1. Cả chín log nạp lại đều xác nhận W4A16, logits hữu hạn và tham số dấu phẩy động ở BF16. [TV4 đã kiểm chứng S17](tv4_week2.md#kiem-chung) và đối chiếu 81 mã tệp trên cả chín bản. Giữ **Output đầy đủ** cho tuần 3. Test vẫn khóa.

### Kết quả thực đo trên Tesla T4

| Khoản đo | Số liệu từ các lượt hoàn tất |
|---|---:|
| AWQ trên chín bản | 6,09 giờ |
| Các bước ngoài AWQ do bộ lượng tử hóa ghi nhận | 5,24 phút |
| Chấm 4.761 dự đoán AWQ dev | 37,23 phút |
| Đỉnh VRAM khi AWQ / khi nạp lại | 5.101,6 / 4.661,1 MiB |
| Dung lượng checkpoint từng bản / tổng | 1.550,03 MiB / 13,62 GiB |
| CT08 đủ ba seed | 104,89 giây, đỉnh 3.013,2 MiB |

Nhật ký R42 dùng `mixed_random.seed-42/attempt-2/checkpoint`. ZIP báo cáo đặt metadata R42 ở cấp trên. Mã kiểm tra đã đối chiếu đường dẫn thực của cả ba lượt dev với log AWQ và lưu lại đúng thư mục lần chạy thứ hai. Các số đo trên chỉ cộng lượt thành công. Không suy ra tổng thời gian trừ vào quota từ bảng này.

Dự toán cập nhật cho tuần 3 là 3,10 giờ để chấm 21.230 dự đoán và benchmark, tương ứng **3,88 giờ khi dự phòng 25%**. Cần cộng thời gian thiết lập, nạp lại, kiểm chứng độc lập và bộ phụ nếu chạy. Nhóm đã xác nhận đủ quota và [chốt 320 dự đoán INV/DIR riêng](../eval/qa/day14_team_decision.md).

### CT08 trên dev

Đã kiểm tra [18 chênh lệch cosine](../eval/results/current/ct08_all.json) từ các vector trung bình được lưu. Cùng một F đo độ gần giữa kích hoạt trên mẫu hiệu chuẩn R hoặc S và câu hỏi dev nhiễu. Bảng dưới ghi trung bình ba seed của cosine S trừ cosine R.

| Lỗi | Lớp 0 | Lớp 14 | Lớp 27 |
|---|---:|---:|---:|
| Mất dấu | +0,001589 | +0,000967 | +0,000360 |
| Đảo ký tự | +0,001454 | +0,001001 | +0,000374 |

Cả 18 giá trị đều dương và nhỏ. Phép đo mô tả độ gần của kích hoạt. [Độ chính xác S so với R](tv4_week2.md) đổi chiều theo seed nên CT08 chưa cho thấy lợi thế dự đoán ổn định.

## Chạy lần đầu

1. Import `notebooks/tv3_week2_kaggle.ipynb` vào Kaggle. Tạo một Dataset **riêng tư** từ `dist/vi-typo-calib-tv3-week2.zip` và gắn bằng **Add Input**. ZIP có chứa dữ liệu nguồn của nhóm, hai phiếu, ID và nhãn để bộ kiểm tra tái dựng phiên bản. Không công khai Dataset hoặc Output.
2. Chọn GPU T4 và bật Internet để cài thư viện và tải Qwen đúng revision. Dùng một thiết bị `cuda:0`, để trống khoảng 17 GiB cho output. Trọng số gốc và cache đặt trong `/kaggle/temp/tv3`.
3. Giữ `UNTIL = "S2026"` để chạy hết. Nếu cần kiểm tra thời gian trước, đặt `"C17"`. Đặt `"S17"` để chạy cả ba phương pháp ở seed đầu. Giữ `CT08 = "off"` khi chưa chắc quota. Chọn **Save Version → Save & Run All** để lưu kết quả của phiên. Theo dõi giờ GPU trên tài khoản. `QUOTA_HOURS` chỉ dùng để cảnh báo.
4. Kiểm tra `tv3_week2/progress_manifest.json` và `qa_dev.json`. Trạng thái `stage_complete` nghĩa là xong đến mã đã chọn. Chỉ `complete` kèm 9 mã, 30 lượt dev và bảng `rs_dev.json` mới đủ đầu ra chính. Sao lưu cả thư mục `tv3_week2/`. File `tv3_week2_reports.zip` chỉ có báo cáo, metadata và dự đoán.

### Thứ tự và điều kiện chuyển bước

| Mốc | Công việc | Điều kiện tiếp tục |
|---|---|---|
| Ngày 8 | C17, 160 chuỗi | So khớp 65.536 token, nạp lại W4A16, kiểm logits hữu hạn, đo thời gian và VRAM, cập nhật dự toán. |
| Ngày 9–10 | R17, S17, mỗi bản 159 chuỗi | Đủ 12 lượt dev gồm F và C/R/S × 3 điều kiện. Dừng trước C42 nếu thiếu bằng chứng hoặc kiểm tra lỗi. |
| Ngày 11–12 | C42, R42, S42, lần lượt 158, 159, 161 chuỗi | Kiểm từng checkpoint và dev. Đủ 21 lượt gồm ba lượt F. |
| Ngày 12–13 | C2026, R2026, S2026, lần lượt 159, 160, 162 chuỗi | 9 checkpoint khác nhau, 27 lượt dev AWQ và 3 lượt F. Kiểm tra bảng ghép R/S của TV1. |
| Ngày 14 | Chạy bù nếu cần, đối chiếu giờ máy, tùy chọn CT08 | Bàn giao bộ chấm và checkpoint để TV4 tự kiểm tra lại. Nhóm chốt giao thức riêng trước test. |

### Chia phiên và xử lý gián đoạn

- Ví dụ ba phiên dùng `S17`, `S42` rồi `S2026`. Mỗi lần giữ Dataset đầu vào và gắn **toàn bộ Output mới nhất** làm Input bổ sung. Notebook nhận diện qua `progress_manifest.json` và chép về đường dẫn ghi được. Nếu có nhiều phiên, chỉ định `PREVIOUS` là đường dẫn thư mục chứa `environment.json`, `quant/` và `progress_manifest.json`. Giữ cùng môi trường và gói nguồn.
- Nếu kernel vẫn chạy, chạy lại ô thực nghiệm với mốc bằng hoặc sau mốc đã hoàn thành. Chương trình kiểm lại mã đầu vào, cấu hình, GPU, thư viện, checkpoint và QA. Lượt AWQ dở chạy lại trong `attempt-2/` hoặc thư mục tiếp theo. Phần chấm dở dùng `--resume` của TV4. Lượt hoàn tất nhưng sai mã kiểm tra sẽ bị từ chối.
- Nhật ký nằm ở `logs/`. Khi gián đoạn, chỉ có thể khôi phục dữ liệu đã lưu bền vững. Nếu Kaggle không lưu phiên lỗi, dùng bản Output tốt mới nhất. Chia phiên khi quota thấp. Tránh thay đổi độ dài, ngân sách hay phương pháp riêng cho từng seed.
- Khi hết VRAM, kiểm tra tiến trình khác trên cùng GPU trước. Batch AWQ đã là 1. Nếu cần đổi cấu hình hoặc dùng offload, lập phiên bản mới và kiểm lại các bản bị ảnh hưởng theo [kế hoạch](../PLAN.md). Không ghép các lượt không tương thích.

## Dữ liệu, CT07 và ngân sách

[TV1](tv1_week2.md) đã cung cấp điểm FP16 và manifest. [TV2](tv2_week2.md) đã đối chiếu 9/9 manifest trên cùng kho 1.000 đoạn. Gói cài đặt tái tạo manifest, kiểm tokenizer với 3.000 chuỗi và so token từng mục qua bộ nạp. Tổng cộng 1.437 chuỗi, 589.824 token. R/S cùng seed giữ nguyên phần chuẩn, mỗi loại lỗi 16.384 token, cùng nguồn `viwiki`.

[TV3](../quant/awq_runner.py) dùng `Qwen/Qwen2.5-1.5B-Instruct` ở revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`. [Cấu hình](../quant/config/awq_w4a16.json) cố định AWQ qua `llmcompressor==0.11.0`, BF16 và SDPA khi tìm tỷ lệ, `duo_scaling=both`, W4A16 đối xứng theo nhóm 128, đích Linear trừ `lm_head`. Dùng đúng token ID từ manifest, giữ thứ tự, không ghép chuỗi hay thêm mẫu chat. Lưu trọng số nén, scale, tokenizer, recipe, mã kiểm tra và dtype thực khi nạp lại. CT07 đo sai số lớp. Hiệu quả chọn mẫu phải kiểm tra qua R và S.

- **Đã đo trên lượt thử tuần 1** · T4 mất 247,19 giây cho AWQ 16 chuỗi, 1.550,03 MiB cho checkpoint, đỉnh 3.417,8 MiB khi lượng tử hóa và 4.644,4 MiB khi nạp lại. Bản thử chỉ có 6.525 token và không được tính vào S17.
- **Dự toán trước C17** · Khoảng 6,26 giờ cho chín lượt AWQ gồm lưu/nạp. Từ lượt thử, ước tính khoảng 12,9 giờ cho phần còn lại gồm AWQ, dev, test và benchmark với 25% dự phòng. Con số này chưa tính cài đặt, nạp lại khi chấm, CT08, kiểm thử phụ và chạy lại độc lập. Có thể dành khoảng 16–20 giờ nếu quota cho phép. Sau mỗi lượt, bộ chạy ước tính lại từ giây/chuỗi, thời gian ngoài AWQ, giây/câu và số chuỗi, câu còn lại.
- **Dev** · Tái dùng F đã lọc theo 177/177/175 ID cho chuẩn/mất dấu/đảo. F đúng lần lượt 127, 122 và 127 câu. Tổng 529 dự đoán F và 4.761 dự đoán cần chạy cho AWQ. Gói không chứa dự đoán của checkpoint thử.
- **Tuần 3** · Dự toán theo số lượng ID được phép dùng, 10 × (711 + 709 + 703) = 21.230 dự đoán chính. Thêm 320 dự đoán INV/DIR ngoài G. Notebook tuần 2 không có tùy chọn chạy test.

## CT08 nếu còn GPU

Sau khi đủ 9 bản, đặt `CT08 = "pilot"`. Chạy 8 chuỗi mỗi nhóm R17, S17, mất dấu dev và đảo ký tự dev để dự toán. Chọn `"17"` hoặc `"all"` cho phép đo chính thức. Có thể đổi CT08 và chạy lại ô cuối trong cùng kernel sau khi đã kiểm tra tiến độ. Không cộng kết quả pilot vào phân tích chính.

[Mã CT08](../quant/ct08.py) dùng F ở FP16 và lấy đầu vào `q_proj` của lớp 0, 14, 27, mỗi lớp 1.536 kênh. Tích lũy trị tuyệt đối bằng FP32, từng chuỗi không padding. Hiệu chuẩn tính mọi vị trí giữ lại, còn dev chỉ lấy token giao với trường câu hỏi bằng offset trong prompt đầy đủ, bỏ token đặc biệt. Đã kiểm bằng tokenizer tuần 1 trên 352 câu nhiễu sau lọc.

| Nguồn | Số chuỗi | Token đi qua F | Token để tính trung bình |
|---|---:|---:|---:|
| Mất dấu dev | 177 | 52.067 | 3.580 |
| Đảo ký tự dev | 175 | 51.758 | 3.768 |
| R17 và S17 | 318 | 131.072 | 131.072 |
| R/S cả ba seed, gồm seed 17 | 960 | 393.216 | 393.216 |

Dùng chung hai vector dev cho các seed ở mỗi lớp. Lưu cả hai giá trị cosine và hiệu S trừ R, tổng cộng 6 hiệu cho seed 17 hoặc 18 hiệu cho cả ba seed. Chỉ diễn giải sự tương đồng quan sát, tránh suy diễn quan hệ nhân quả.

## Đầu ra và kiểm tra tại máy cá nhân

| Đường dẫn trong `tv3_week2/` | Người dùng và nội dung |
|---|---|
| `quant/<method>.seed-<seed>/` | TV3 và TV4 dùng `run_meta.json` và `checkpoint/`. Sau lượt lỗi, theo đường dẫn `checkpoint` trong tiến độ để chọn đúng thư mục. |
| `per_item/`, `qa_dev.json`, `rs_dev.json` | TV1/TV4 nhận các điểm A–D, dự đoán, ID, QA và chênh lệch R/S trên dev. |
| `preflight.json`, `progress_manifest.json`, `environment.json`, `packages.txt` | TV2/TV3 đối chiếu token, nguồn, revision, GPU, thời gian, dự toán, VRAM và các lượt thành công. |
| `ct08_*.json` | TV1/TV3 nhận số token, vector, mã phiên bản, thời gian, VRAM và kết quả theo lớp nếu đã chạy. |

Để tạo lại ZIP, giải nén kết quả Kaggle tuần 1 trong `outputs/week1/`. Chạy từ gốc dự án bằng môi trường CPU đã cài các thư viện dữ liệu.

~~~powershell
python -X utf8 scripts/tv2_week2.py --handoff outputs/week1
python -X utf8 scripts/build_tv3_week2.py
python -X utf8 -m unittest discover -s tests -v
~~~

Để đối chiếu sau khi chạy đủ chín bản, giải nén ZIP báo cáo vào `outputs/week2/tv3_results/`. Các lệnh này kiểm tra log và dự đoán. Cần giữ cả thư mục trọng số để nạp lại độc lập.

~~~powershell
python -X utf8 scripts/tv2_week2.py --handoff outputs/week1 --awq-runs outputs/week2/tv3_results/quant
python -X utf8 scripts/tv1_compare_dev.py --dev-dir outputs/week2/tv3_results/per_item
python -X utf8 eval/src/qa_checks.py --split dev --results-dir outputs/week2/tv3_results/per_item --out outputs/week2/qa_tv3.json
~~~
