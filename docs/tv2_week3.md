# TV2 tuần 3 · Dữ liệu và lỗi tiếng Việt

Trên dev, FP16 đổi đáp án ở 12/177 cặp mất dấu và 13/175 cặp đảo ký tự. Riêng mất dấu, **6 lần đổi xảy ra khi số token của câu hỏi giữ nguyên**. Vì thế cần xem cả từ bị sửa và ngữ cảnh khi đọc bảng TIR.

[Slide 4–5 và lời trình bày](tv2_slides_4_5.pptx) · [Số liệu dev](../data/tv2/week3/summary.json) · [Bảng từng cấu hình](../data/tv2/week3/transitions.csv) · [25 cặp đổi đáp án](../data/tv2/week3/changes.csv) · [Ghi chú kiểm nghĩa](../data/tv2/week3/observations.csv)

## Nguồn và cách chia

- **Hiệu chuẩn.** [Wikipedia tiếng Việt tháng 11/2023](https://huggingface.co/datasets/wikimedia/wikipedia/tree/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.vi), [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). Mỗi [đoạn](../data/tv2/candidates.jsonl) giữ tiêu đề, phiên bản và đường dẫn về bài của các tác giả Wikipedia. Trong 10.000 bài đầu của phần dữ liệu thứ nhất, nhóm xáo thứ tự bằng seed 17 và xét 1.223 bài. Có 221 bài quá ngắn và 2 bài gần trùng, còn 1.000 đoạn từ 1.000 bài. Lọc trùng bằng cụm 5 từ, ngưỡng 50% trên bên ngắn hơn, so với cả Belebele và các đoạn đã chọn. Cách lọc có thể bỏ sót diễn đạt tương đương. Việc chỉ lấy đầu bài từ một phần kho cũng giới hạn chủ đề và văn phong.
- **Đọc hiểu.** [Belebele vie_Latn](https://huggingface.co/datasets/facebook/belebele/blob/c8e56b6fb6e58e7000e648ffb8828375ac7c059b/data/vie_Latn.jsonl), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Từ danh sách ID đoạn đã sắp xếp, lấy ngẫu nhiên 20% số đoạn cho dev với seed 17. Mọi câu cùng đoạn đi cùng tập. Trước lọc có 180 câu trên 98 đoạn dev và 720 câu trên 390 đoạn test. Hai tập không chung đoạn. Mỗi dòng lưu nguồn ở trường `link`. Nhóm chỉ tạo lỗi trên câu hỏi, giữ nguyên đoạn đọc, lựa chọn và nhãn.

### CT01 · Tạo lỗi và mật độ thực

Văn bản ở dạng NFC. [Hàm tạo lỗi](../vi_typo_calib/noise.py) xét các chuỗi chữ cái viết thường, bỏ qua chuỗi có số, chữ hoa và vùng tên được bảo vệ. Một đơn vị có thể chỉ là một tiếng. Với từng ID và loại lỗi, seed 17 cố định vị trí sửa. Các seed 17, 42 và 2026 khi chọn dữ liệu AWQ không sinh lại lỗi.

Bỏ cả dấu thanh và dấu chữ, kể cả đ → d, trên khoảng 10% tiếng có dấu. Với lỗi đảo, chọn khoảng 5% tiếng dài từ bốn ký tự có thể hoán đổi hai ký tự kề nhau khác nhau. Nếu có k vị trí hợp lệ, số vị trí sửa là `max(1, floor(k × p + 0.5))` khi k > 0. Nếu k = 0 thì thiếu biến thể. Quy tắc tối thiểu một lỗi khiến tỷ lệ đảo trên câu ngắn cao hơn mức đặt.

| Văn bản trước phân xử | Mất dấu, số sửa / đủ điều kiện | Đảo ký tự, số sửa / đủ điều kiện |
|---|---:|---:|
| 1.000 phần đầu Wikipedia | 16.556 / 164.965 (10,04%) | 4.029 / 79.897 (5,04%) |
| 180 câu dev | 228 / 2.207 (10,33%) | 178 / 1.022 (17,42%) |
| 720 câu test, theo metadata | 968 / 9.102 (10,64%) | 712 / 4.141 (17,19%) |

Đây là mật độ mô phỏng. Sau lọc, 177 cặp mất dấu trên dev có 224 vị trí sửa, 175 cặp đảo có 175 vị trí sửa. Một câu có nhiều vị trí vẫn chỉ đóng góp một cặp cho mỗi loại lỗi.

### CT02 · Kiểm nghĩa và mẫu số

Khi đọc lại câu lỗi cùng đoạn văn và bốn lựa chọn, nhãn đúng phải giữ nguyên. Dự đoán của mô hình không tham gia quyết định này. [Phiếu TV1](../data/tv2/review_tv1.csv) và [phiếu TV2](../data/tv2/review_tv2.csv) dùng chung nguồn đánh giá. Có 44/50 quyết định trùng ở mất dấu và 46/50 ở đảo ký tự. Con số 90/100 chỉ mô tả hai phiếu, không đo đồng thuận độc lập.

Mẫu gồm 17 cặp dev và 83 cặp test. [Cách lấy mẫu](../vi_typo_calib/week1.py) chỉ chọn câu tạo được cả hai lỗi, lấy 50 câu cho mất dấu trước rồi lấy 50 câu khác cho đảo ký tự. Vì thế mẫu bỏ qua các câu không đảo được, còn tỷ lệ hai loại lỗi do nhóm ấn định. Không ngoại suy tỷ lệ loại 13/100 sang toàn bộ dữ liệu.

[Phân xử](../data/tv2/adjudication.json) đã giải quyết cả 10 bất đồng, giữ 87 và loại 13 cặp trong mẫu. Tính cả [kiểm nhãn riêng](../eval/qa/label_adjudication.md), nhóm loại 12 câu gốc ở mọi điều kiện và hai biến thể riêng. Ngoài ra có [10 câu thiếu vị trí đảo](../data/tv2/missing_pairs.json). [Bản khóa 27/12/2026](../data/tv2/version.json) được giữ nguyên theo [quyết định ngày 14](../eval/qa/day14_team_decision.md).

| Tập sau lọc | Đoạn còn câu chuẩn | Chuẩn | Cặp mất dấu | Cặp đảo | ID đủ cả ba bản |
|---|---:|---:|---:|---:|---:|
| Dev | 98 | 177 | 177 | 175 | 175 |
| Test, chỉ kiểm danh sách ID | 389 | 711 | 709 | 703 | 701 |

Ghép theo `item_id` trong từng loại lỗi và kiểm `passage_id` theo [danh sách đã khóa](../data/tv2/active_manifest.jsonl). Dùng 177 và 175 làm mẫu số riêng khi so câu lỗi với câu chuẩn trên dev. Chỉ lấy giao 175 ID khi phép tính đòi hỏi đủ ba bản. Với F và 9 bản AWQ, 30 lượt dev có 10 × (177 + 177 + 175) = 5.290 dự đoán. Dùng lại dự đoán chuẩn để ghép thành 10 × (177 + 175) = 3.520 dòng, gồm nhiều lần đo trên cùng câu.

## CT03 · TIR và thay đổi đáp án trên dev

Theo [kế hoạch](../PLAN.md), nhóm tính TIR = (số token sau sửa − số token gốc) / số token gốc. Dùng tokenizer Qwen2.5-1.5B-Instruct đã chốt, không thêm token đặc biệt. Trên Wikipedia chỉ tính phần đầu, bỏ 64 token đích. TIR trung bình lần lượt là 1,781% và 1,885% cho mất dấu và đảo. Trên Belebele chỉ đếm câu hỏi, bỏ đoạn đọc, chỉ dẫn và lựa chọn.

Với FP16, biên nhãn đúng bằng điểm log của nhãn đúng trừ điểm log cao nhất trong ba nhãn còn lại. Lấy biên câu chuẩn trừ biên câu lỗi. Giá trị dương nghĩa là lợi thế của nhãn đúng giảm.

| Lỗi | TIR trung bình / trung vị | Giảm biên trung bình [CI 95%] | Spearman giữa TIR và giảm biên [CI 95%] |
|---|---:|---:|---:|
| Mất dấu | 2,371% / 0% | 0,4103 [0,1990 đến 0,6544] | 0,0041 [−0,1414 đến 0,1460] |
| Đảo ký tự | 9,384% / 8,333% | 0,2890 [0,0154 đến 0,5904] | 0,0230 [−0,1159 đến 0,1613] |

Dùng hạng trung bình khi đồng hạng. [TV4](../eval/results/stats/bootstrap__dev.csv) lấy lại mẫu 5.000 lần theo đoạn, seed 2026, lấy phân vị 2,5% và 97,5%. Tập rút mẫu gồm 98 đoạn, trong đó 98 đoạn có cặp mất dấu và 97 đoạn có cặp đảo. Trên dev, mức giảm biên khi mất dấu cùng hướng H1a. Cả hai khoảng của Spearman đều chứa 0, chưa đủ bằng chứng cho H1b. Cần chờ test để kết luận theo giao thức.

| Lỗi | Đúng trước → sau | Giữ đáp án | Đúng → sai | Sai → đúng | Sai → sai khác | Giữ đáp án và giảm biên |
|---|---:|---:|---:|---:|---:|---:|
| Mất dấu | 127 → 122 trên 177 | 165 | 8 | 3 | 1 | 103/165 |
| Đảo ký tự | 126 → 127 trên 175 | 162 | 6 | 7 | 0 | 99/162 |

Tỷ lệ giữ đáp án là 93,22% và 92,57%. Với lỗi đảo, số câu đúng tăng một dù biên trung bình giảm. Hai chỉ số đo hai khía cạnh khác nhau. Biên vẫn có thể giảm khi đáp án đứng đầu không đổi.

| Số token | Đổi đáp án khi mất dấu | Đổi đáp án khi đảo |
|---|---:|---:|
| Giảm | 1/8 | Không có cặp |
| Giữ nguyên | 6/88 | 0/10 |
| Tăng | 5/81 | 13/165 |

Trên 177 câu chuẩn dev, nhóm gom các tiếng có cùng dạng sau khi bỏ dấu và chuyển chữ thường. Có 112 cặp mất dấu chứa ít nhất một vị trí ứng với nhiều cách viết trong tập này. FP16 đổi đáp án ở 10/112 cặp đó và 2/65 cặp còn lại. Đây là dấu hiệu để chọn ví dụ đọc lại. Nhiều cách viết có thể chỉ còn một cách đọc phù hợp với ngữ cảnh. Ngược lại, từ ít gặp có thể vắng trong 177 câu.

## Đọc lại các câu đổi đáp án

Ghép hai bảng [thay đổi](../data/tv2/week3/changes.csv) và [nhận xét](../data/tv2/week3/observations.csv) theo `condition` và `item_id`. 25 cặp thuộc 23 câu gốc, có hai câu đổi ở cả hai loại lỗi. Các trích đoạn dưới đây lấy từ [Belebele dev](../data/tv2/dev.jsonl), đường dẫn đi kèm là nguồn đoạn đọc trong dữ liệu.

- [Thời gian](https://en.wikibooks.org/wiki/Wikijunior:How_Things_Work/Time), `bele-b3bd35865d02c169-2`. Trong “dùng de so sánh”, “de” là “để”. Số token giữ ở 23 nhưng F đổi từ A (độ dài) sang B (chu kỳ). Cả hai khái niệm đều xuất hiện trong đoạn.
- [Đường đèo](https://en.wikivoyage.org/wiki/Winter_driving), `bele-591d5128433f4fe3-1`. Trong “ít vấn de nhất”, “de” là “đề”. Câu còn mất dấu ở “núi”, số token tăng từ 30 lên 31. F đổi từ D sang B, cả hai đều sai. Nhãn A (giao thông đông đúc) dựa vào loại trừ vì đoạn không xếp hạng trực tiếp các rủi ro. Khó tách tác động của một tiếng trong ví dụ này.
- [Lốc xoáy](https://en.wikivoyage.org/wiki/Tornado_safety), `bele-06c09c461e5cb423-1`. “Tro” có thể ứng với “trò” hoặc “trở” trong dev. Cụm “tro thành” gợi cách đọc “trở thành”. F đổi từ D (chạm đất) sang C (xổ ra từ mây) dù cả hai câu có 19 token.
- [Phát biểu của Hu](https://en.wikinews.org/wiki/China_promises_cut_in_carbon_dioxide_emissions), `bele-f0a8f200e6d0c611-2`. Trong “Hu khnôg đề cập đến điều gì?”, đọc sót phủ định sẽ đảo chiều câu hỏi. F đổi từ D sang B khi câu tăng từ 8 lên 11 token. Hu có đưa ra lời khuyên nhưng không nêu con số cắt giảm.
- [Mộ Tutankhamun](https://en.wikivoyage.org/wiki/Valley_of_the_Kings), `bele-30ce34a568ca4426-1`. Cũng đảo chữ trong “không”, lần này thành “kôhng”. Câu tăng từ 16 lên 19 token, F đổi từ B sang D và trả lời đúng. Của cải đã chuyển đi, còn phần đầu xác ướp vẫn thấy được.

**Giới hạn khi rà muộn.** Câu `bele-1056f6b76569672f-1` dễ lẫn người truyền bệnh với tác nhân gây bệnh. Câu `bele-bcb61618efc03395-1` hỏi về một quốc gia nhưng đáp án nêu chính phủ Vichy. Những chỗ này đã có trong câu chuẩn. Với các ví dụ trên, chưa đủ căn cứ để kết luận lỗi gõ buộc người đọc đổi nhãn. Rà các cặp F đổi lựa chọn có thể bỏ sót trường hợp đổi nghĩa mà F vẫn trả lời như cũ. Giữ nguyên tập chính, phiếu và nhãn sau khi xem kết quả.

## Bộ kiểm thử hành vi

[Bộ đã cân bằng](../data/tv2/week2/behavioral_inputs.jsonl) gồm 5 nhóm mỗi thành viên, tổng cộng 20 nhóm × 4 đầu vào. Từng điều kiện có 5 nhãn A, 5 B, 5 C và 5 D. Dùng thứ tự lựa chọn sau khi cân bằng. Ví dụ `tv2-01` hỏi ai nhặt khăn, đáp án A (bác tài) cho cả ba cách viết. Khi chuyển sang hỏi ai trả khăn tại quầy, nhãn chuyển sang C (nhân viên trực bến).

TV4 chấm riêng F, C17, R17, S17, tối đa 320 dự đoán. Với mỗi mô hình, báo số nhóm đúng cả câu chuẩn và câu lỗi trên 20 nhóm cho từng lỗi (INV). Với DIR, yêu cầu đúng cả câu chuẩn lẫn câu đổi nghĩa theo nhãn mới. Không gộp vào G. Hiện chỉ kiểm được đầu vào.

## Tái lập trên CPU

Từ gốc repo, dùng môi trường Python của nhóm. Cần [tokenizer đã chốt](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/resolve/989aa7980e4cf806f80c7fef2b1adb7bc71aa306/tokenizer.json) tại `.cache/raw/tokenizer.json`. Nếu thiếu, chạy dòng đầu một lần. Không cần tải trọng số.

```powershell
python -X utf8 -c "from pathlib import Path; from scripts.tv2_week2 import tokenizer; tokenizer(Path('.cache/raw/tokenizer.json'))"
python -X utf8 scripts/tv2_week3.py
python -X utf8 -m unittest discover -s tests -p test_tv2_week3.py
```

[Script](../scripts/tv2_week3.py) kiểm mã SHA-256 theo phiên bản, tạo lại lỗi và vị trí trên 1.000 phần đầu Wikipedia và 180 câu dev, đối chiếu số token của 352 cặp với [tuần 2](../data/tv2/week2/dev_tir.csv). Script kiểm 30 lượt, 9 mã checkpoint, [từng dòng ghép cặp](../eval/results/stats/pairs__dev.csv) và khoảng tin cậy H1a, H1b với TV4. Kết quả ở `outputs/week3/tv2/dev/`. Bảng `edits.csv` đếm từ ký tự số 0 trên văn bản gốc. Bảng `pairs.csv` giữ cả các trường hợp không đổi đáp án.

Để minh họa một bước tiền xử lý, chạy sau khi tạo bảng.

```powershell
Import-Csv outputs/week3/tv2/dev/edits.csv -Encoding UTF8 |
    Where-Object { $_.replacement -eq 'de' } |
    Format-Table item_id,offset,original,replacement,forms
```

Hai dòng cần thấy là “đề” ở vị trí 41 và “để” ở vị trí 35. Cùng dạng “de”, cách phục hồi phụ thuộc vào cụm từ ở hai bên.

**Khi nhóm mở test.** Chờ quyết định mở test, cấu hình đánh giá, đủ 30 lượt chính và hai bảng `pairs__test.csv`, `bootstrap__test.csv` của TV4 trong `eval/results/stats/`. Lúc đó dùng `--split test --allow_test` và `--results` trỏ đến thư mục dự đoán nếu khác `eval/results/current/per_item`. Đối chiếu 21.230 dự đoán với mẫu số từng điều kiện, rà ví dụ mới và cập nhật phần kết quả riêng. Chưa chạy bước này.

## Bàn giao

Gói TV2 gồm nguồn, giấy phép và quy tắc ở trên, toàn bộ `data/tv2/`, câu phụ của ba thành viên còn lại, biên bản, mã kiểm tra, kết quả dev cần để đối chiếu và hai slide. Dùng nội bộ theo quy định khóa test của nhóm. Từ bản commit cần bàn giao, chạy tại gốc repo để tạo lại gói.

```powershell
New-Item -ItemType Directory -Force dist | Out-Null
git -c core.autocrlf=false archive --format=zip --output=dist/tv2_week3.zip HEAD -- PLAN.md pyproject.toml requirements-kaggle.txt configs `
    data/tv2 data/tv1/behavioral.jsonl data/tv3/behavioral.jsonl data/tv4/behavioral.jsonl `
    docs/tv2_week1.md docs/tv2_week2.md docs/tv2_week3.md docs/tv2_slides_4_5.pptx `
    eval/__init__.py eval/config eval/data eval/qa eval/results/diagnostics/day14_gate.json `
    eval/results/current/progress_manifest.json eval/results/current/quant eval/results/current/per_item `
    eval/results/stats/pairs__dev.csv eval/results/stats/bootstrap__dev.csv eval/src `
    quant/__init__.py quant/config quant/manifest_adapter.py `
    scripts/tv1_week2.py scripts/tv1_week3.py scripts/tv1_compare_dev.py `
    scripts/tv2_week2.py scripts/tv2_week3.py tests/test_tv2_week3.py vi_typo_calib
```
