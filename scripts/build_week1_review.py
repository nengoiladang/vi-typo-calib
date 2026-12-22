"""Build an offline packet for one independent reader. No preliminary decisions or model outputs."""

import argparse
import html
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vi_typo_calib.data import read_jsonl
from vi_typo_calib.review import read_sheet


def build_packet(output):
    tv2 = ROOT / "data/tv2"
    form = tv2 / "review_tv2.csv"
    sheet = read_sheet(form)
    if len(sheet) != 100 or any(r[k] for r in sheet for k in ("decision", "reason", "reviewed_at", "adjudication")):
        raise ValueError("An unfilled second review sheet is required")
    questions = {r["question_id"]: r for s in ("dev", "test") for r in read_jsonl(tv2 / f"{s}.jsonl")}
    page = ["""<!doctype html><html lang="vi"><meta charset="utf-8">
<title>Đọc độc lập 100 cặp câu hỏi</title>
<style>
body{font:17px/1.55 system-ui;color:#1d3348;background:#eff3f6;max-width:850px;margin:auto;padding:1rem}
article,header{background:white;padding:1.5rem;margin:1rem 0;border-radius:12px}
h1{font-size:1.5rem}h2{font-size:1.15rem;color:#125e63;margin:0}
small{color:#526781}summary,a{color:#125e63;cursor:pointer}
nav{display:grid;grid-template-columns:repeat(10,1fr);text-align:center}
nav a{padding:4px}details{margin-top:1rem}li{margin-bottom:.35rem}
@media print{article{break-inside:avoid}nav,a{display:none}}
</style><header id="top"><h1>Đọc độc lập 100 cặp câu hỏi</h1>
<p>Mở <b>review_tv2.csv</b> bên cạnh tài liệu này. Số thứ tự bên dưới tính từ dòng dữ liệu đầu tiên.
Đối chiếu mã cặp trước khi ghi nhận xét. Đọc câu gốc và biến thể với cùng đoạn văn và bốn lựa chọn, rồi mở nhãn nguồn để đối chiếu.</p>
<p>Kiểm tra ý nghĩa, phủ định, số, tên riêng và tính duy nhất của đáp án. Nếu có vấn đề, chỉ rõ nó xuất hiện ở câu gốc hay ở biến thể.
Điền <b>reviewer</b>, <b>decision</b> (keep, revise hoặc exclude), <b>reason</b> và <b>reviewed_at</b> (YYYY-MM-DD).
Để trống <b>adjudication</b> cho đến khi đối chiếu hai phiếu. Lưu CSV UTF-8.</p>
<p>Chỉ sử dụng trong nhóm trước khi mở test. Nguồn Belebele vie_Latn, CC BY-SA 4.0. Nhóm đã tạo biến thể trên câu hỏi.</p>
<nav>""", "".join(f'<a href="#q{i}">{i}</a>' for i in range(1, 101)), "</nav></header>"]
    for index, r in enumerate(sheet, 1):
        q = questions[r["question_id"]]
        if q["question"] != r["clean_question"] or q["noisy_questions"][r["noise_type"]] != r["noisy_question"]:
            raise ValueError(f"Source mismatch at row {index}")
        choices = "".join(f"<li>{html.escape(q['mc_answer' + str(i)])}</li>" for i in range(1, 5))
        answer = "ABCD"[int(q["correct_answer_num"]) - 1]
        kind = "Bỏ dấu" if r["noise_type"] == "strip_diacritics" else "Đảo ký tự"
        page.append(f"""<article id="q{index}"><h2>{index} / 100 &nbsp; {kind}</h2>
<small>{html.escape(r["pair_id"])}</small><p>{html.escape(q["flores_passage"])}</p>
<p><b>Câu gốc</b><br>{html.escape(r["clean_question"])}</p>
<p><b>Biến thể</b><br>{html.escape(r["noisy_question"])}</p>
<ol type="A">{choices}</ol>
<details><summary>Đối chiếu nhãn Belebele</summary><p>{answer}</p></details>
<p><a href="#top">Về mục lục</a></p></article>""")
    page.append("</html>")
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as z:
        z.write(form, form.name)
        z.writestr("doc_100_cap.html", "\n".join(page))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "dist/week1_review_tv2.zip")
    print(build_packet(parser.parse_args().output))
