"""Verify data/tv2/ files against the SHA-256 table in version.json and write eval/qa/tv2_data_integrity.md.

Only hashes files and counts lines; never prints test-question content.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vi_typo_calib.data import file_digest  # noqa: E402


def check(tv2_dir: Path) -> dict:
    version = json.loads((tv2_dir / "version.json").read_text(encoding="utf-8"))
    rows = []
    for name, expected in sorted(version["sha256"].items()):
        path = tv2_dir / name
        if not path.exists():
            rows.append({"file": name, "expected": expected, "actual": None, "ok": False, "lines": None})
            continue
        actual = file_digest(path)
        lines = sum(1 for _ in path.open("rb")) if name.endswith(".jsonl") else None
        rows.append({"file": name, "expected": expected, "actual": actual, "ok": actual == expected, "lines": lines})
    return {"status": version.get("status"), "seed": version.get("seed"),
            "questions": version.get("questions"), "rows": rows,
            "all_ok": all(r["ok"] for r in rows)}


def render(report: dict) -> str:
    out = ["# Kiểm tra toàn vẹn dữ liệu TV2\n\n",
           f"- Trạng thái dữ liệu theo `version.json`: **`{report['status']}`** (chưa khóa: chờ TV1/TV2 rà nghĩa độc lập)\n",
           f"- Seed tạo lỗi: `{report['seed']}`; số câu khai báo: `{report['questions']}`\n",
           f"- Kết quả: **{'TẤT CẢ KHỚP' if report['all_ok'] else 'CÓ FILE LỆCH — dừng và báo TV2'}**\n\n",
           "Sinh bởi `python eval/src/tv2_integrity.py`. `review_tv1.csv` / `review_tv2.csv` không nằm trong bảng hash (để từng người điền riêng).\n\n",
           "| File | Số dòng | SHA-256 thực tế | Khớp version.json |\n| --- | ---: | --- | --- |\n"]
    for r in report["rows"]:
        out.append(f"| `{r['file']}` | {r['lines'] if r['lines'] is not None else '-'} | `{r['actual']}` | {'có' if r['ok'] else 'KHÔNG'} |\n")
    return "".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tv2-dir", default=str(ROOT / "data" / "tv2"))
    ap.add_argument("--out", default=str(ROOT / "eval" / "qa" / "tv2_data_integrity.md"))
    args = ap.parse_args()
    report = check(Path(args.tv2_dir))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(report), encoding="utf-8")
    print(json.dumps({"all_ok": report["all_ok"], "status": report["status"], "out": str(out)}, ensure_ascii=False))
    if not report["all_ok"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
