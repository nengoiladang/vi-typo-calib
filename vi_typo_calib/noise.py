"""Tạo biến thể cố định theo ID, độc lập với thứ tự đọc và seed chọn mẫu."""
import random
import re
import unicodedata

from .data import NOISE_TYPES, digest


def strip_marks(word):
    decomposed = unicodedata.normalize("NFD", word.replace("đ", "d").replace("Đ", "D"))
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def variants(text, sample_id, seed, protected=()):
    eligible = {kind: [] for kind in NOISE_TYPES}
    blocked = list(protected)
    for match in re.finditer(r"\w+", text):
        word = match.group()
        start, end = match.span()
        if not word.isalpha() or not word.islower():
            blocked.append((start, end))
            continue
        if any(start < b and a < end for a, b in protected):
            continue
        if strip_marks(word) != word:
            eligible["strip_diacritics"].append(match)
        if len(word) >= 4 and len(set(word)) > 1:
            eligible["swap_adjacent"].append(match)

    noisy = {}
    metadata = {"seed": seed, "version": 1, "protected": blocked}
    for kind, rate in zip(NOISE_TYPES, (0.10, 0.05)):
        rng = random.Random(digest([seed, sample_id, kind]))
        pool = eligible[kind]
        count = max(1, int(len(pool) * rate + 0.5)) if pool else 0
        edits = []
        result = text
        for match in sorted(rng.sample(pool, count), key=lambda m: -m.start()):
            word = match.group()
            if kind == "strip_diacritics":
                replacement = strip_marks(word)
            else:
                pos = rng.choice([i for i in range(len(word)-1) if word[i] != word[i+1]])
                replacement = word[:pos] + word[pos:pos+2][::-1] + word[pos+2:]
            result = result[:match.start()] + replacement + result[match.end():]
            edits.append([match.start(), word, replacement])
        if count:
            noisy[kind] = result
        metadata[kind] = {"requested": rate, "eligible": len(pool), "changed": count,
                          "actual": count / len(pool) if pool else None, "edits": edits}
    return noisy, metadata
