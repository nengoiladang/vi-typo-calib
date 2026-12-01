"""Regenerate 20 ORIGINAL SYNTHETIC examples; this is not TV2's noise pipeline."""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import unicodedata
from pathlib import Path

OPENINGS = [
    "Thư viện của trường có một góc nhỏ để học sinh đọc sách và trao đổi những điều vừa học được.",
    "Trong giờ thực hành, nhóm học sinh đặt các chậu cây ở những vị trí nhận lượng ánh sáng khác nhau.",
    "Bài học về bản đồ bắt đầu bằng việc tìm đường từ cổng trường đến phòng học trên một sơ đồ đơn giản.",
    "Nhóm phụ trách báo tường chia công việc thành viết bài, kiểm tra thông tin và sắp xếp hình minh họa.",
    "Khi làm thí nghiệm với nước, học sinh dùng những chiếc cốc giống nhau để dễ so sánh kết quả quan sát.",
    "Câu lạc bộ đọc sách chọn một truyện ngắn rồi để mỗi thành viên trình bày cách hiểu của mình về nhân vật.",
    "Giáo viên hướng dẫn học sinh ghi lại câu hỏi trước khi tìm câu trả lời trong tài liệu của buổi học.",
    "Trong buổi học thủ công, mỗi nhóm chuẩn bị giấy, kéo và thước để cùng làm một mô hình ngôi nhà.",
    "Bảng theo dõi của lớp ghi thời điểm gieo hạt và những thay đổi xuất hiện trong từng chậu cây nhỏ.",
    "Bài tập tìm hiểu lịch sử địa phương khuyến khích học sinh so sánh lời kể với những tư liệu được lưu lại.",
    "Người chăm sóc vườn kiểm tra độ ẩm của đất vào buổi sáng trước khi quyết định lượng nước cần tưới.",
    "Con đường ven hồ có những hàng cây tạo bóng mát cho người đi bộ vào những ngày trời nhiều nắng.",
    "Gia đình sắp xếp các loại rau vào những ngăn riêng để việc chuẩn bị bữa ăn hằng ngày thuận tiện hơn.",
    "Nhóm tình nguyện đặt thùng thu gom giấy ở nơi dễ nhìn thấy và hướng dẫn người dân phân loại vật liệu.",
    "Trong khu vườn nhỏ, những bông hoa có màu sắc khác nhau thường thu hút nhiều loại côn trùng ghé qua.",
    "Người thợ kiểm tra từng bộ phận của chiếc xe đạp rồi ghi lại những vị trí cần điều chỉnh hoặc thay thế.",
    "Buổi sinh hoạt của khu phố dành thời gian trao đổi cách giữ lối đi chung sạch sẽ và thuận tiện cho mọi người.",
    "Người bán hàng ghi số lượng sản phẩm còn lại vào cuối ngày để chuẩn bị đủ hàng cho buổi chợ tiếp theo.",
    "Những người đi bộ chọn điểm nghỉ gần bóng cây và mang theo bình nước khi tham gia chuyến dã ngoại.",
    "Một nhóm bạn chuẩn bị bữa ăn chung bằng cách thống nhất thực đơn rồi chia nhau việc mua và sơ chế thực phẩm.",
]


def strip_marks(word):
    return "".join(char for char in unicodedata.normalize("NFD", word)
                   if unicodedata.category(char) != "Mn").replace("đ", "d").replace("Đ", "D")


def demo_noise(text, variant, candidate_id):
    seed = int(hashlib.sha256(f"17/{candidate_id}/{variant}".encode()).hexdigest(), 16)
    rng = random.Random(seed)
    words = list(re.finditer(r"[^\W\d_]+", text, flags=re.UNICODE))
    eligible = [w for w in words if not w.group()[0].isupper() and
                (strip_marks(w.group()) != w.group() if variant == "strip_diacritics" else
                 len(w.group()) >= 4 and any(a != b for a, b in zip(w.group(), w.group()[1:])))]
    rate = 0.10 if variant == "strip_diacritics" else 0.05
    count = max(1, math.floor(len(eligible) * rate + 0.5))
    selected = sorted(rng.sample(eligible, count), key=lambda word: word.start(), reverse=True)
    for match in selected:
        word = match.group()
        if variant == "strip_diacritics":
            changed = strip_marks(word)
        else:
            index = rng.choice([i for i in range(len(word) - 1) if word[i] != word[i + 1]])
            changed = word[:index] + word[index + 1] + word[index] + word[index + 2:]
        text = text[:match.start()] + changed + text[match.end():]
    return text, {"seed": 17, "requested_rate": rate, "eligible_words": len(eligible),
                  "changed_words": count, "actual_rate": count / len(eligible),
                  "implementation": "synthetic-fixture-only-v1"}


def main():
    rows = []
    for index, opening in enumerate(OPENINGS, 1):
        candidate_id = f"synthetic-{index:02d}"
        body = opening + " Mọi người cùng ghi chép cẩn thận để có thể đối chiếu thông tin sau đó. Những quan sát cụ thể giúp buổi trao đổi có thêm ví dụ rõ ràng và gần gũi với cuộc sống."
        prefix = body[:235].rsplit(" ", 1)[0]
        assert 210 <= len(prefix) <= 235
        continuation = (". Sau hoạt động, các thành viên xem lại những điều đã ghi chép và trao đổi về điểm còn chưa rõ. "
                        "Họ giữ lại các ví dụ cụ thể để người khác có thể hiểu cách thực hiện. "
                        "Khi xuất hiện thông tin khác nhau, cả nhóm kiểm tra lại nguồn trước khi đưa ra nhận xét. "
                        "Cách làm này giúp phần trình bày có trình tự và dễ theo dõi hơn trong buổi gặp tiếp theo.")
        variants, metadata = {}, {}
        for variant in ("strip_diacritics", "swap_adjacent"):
            variants[variant], metadata[variant] = demo_noise(prefix, variant, candidate_id)
        rows.append({"id": candidate_id, "document_id": f"original-smoke-document-{index:02d}",
                     "source": "original-synthetic-fixture", "stratum": "hoc_tap" if index <= 10 else "doi_song",
                     "split": "calibration", "synthetic": True, "clean_prefix": prefix,
                     "continuation": continuation, "noisy_prefixes": variants, "noise_metadata": metadata})
    output = Path(__file__).resolve().parents[1] / "examples" / "candidates20.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    print(f"Wrote {len(rows)} synthetic examples to {output}")


if __name__ == "__main__":
    main()
