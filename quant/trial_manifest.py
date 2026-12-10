"""Build an 8-16 sequence Week 1 trial manifest with the pinned Qwen tokenizer (no chat template)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from vi_typo_calib.data import digest, read_jsonl, write_json
from .manifest_adapter import load_and_validate_manifest, load_quant_config

BUILTIN_TRIAL_PASSAGES = [
    "Hà Nội là thủ đô của nước Cộng hòa xã hội chủ nghĩa Việt Nam, nằm ở vùng đồng bằng sông Hồng với lịch sử hơn một nghìn năm văn hiến.",
    "Thành phố Hồ Chí Minh là trung tâm kinh tế, tài chính và giáo dục lớn nhất cả nước, thu hút hàng triệu lao động và sinh viên từ nhiều tỉnh thành.",
    "Vịnh Hạ Long thuộc tỉnh Quảng Ninh nổi tiếng với hàng nghìn đảo đá vôi lớn nhỏ và được UNESCO công nhận là Di sản Thiên nhiên Thế giới.",
    "Phở là món ăn truyền thống của Việt Nam, gồm bánh phở, nước dùng ninh từ xương và thịt bò hoặc thịt gà kèm các loại rau thơm.",
    "Sông Mê Kông chảy qua nhiều quốc gia Đông Nam Á trước khi đổ ra Biển Đông qua hệ thống chín cửa sông ở đồng bằng sông Cửu Long.",
    "Vườn quốc gia Phong Nha Kẻ Bàng có hệ thống hang động đá vôi kỳ vĩ, trong đó hang Sơn Đoòng được ghi nhận là hang động tự nhiên lớn nhất thế giới.",
    "Áo dài là trang phục truyền thống mang đậm bản sắc văn hóa Việt Nam, thường được mặc trong các dịp lễ tết, sự kiện trang trọng và môi trường học đường.",
    "Tiếng Việt thuộc ngữ hệ Nam Á, sử dụng bảng chữ cái Latinh kết hợp với hệ thống sáu thanh điệu giúp phân biệt nghĩa của các từ có cùng âm đầu và vần.",
    "Đà Lạt nằm trên cao nguyên Lâm Viên với khí hậu ôn hòa quanh năm, nổi tiếng về trồng hoa, rau ôn đới và cảnh quan rừng thông.",
    "Cố đô Huế lưu giữ quần thể di tích triều Nguyễn, nhã nhạc cung đình và nhiều công trình kiến trúc cổ kính bên dòng sông Hương.",
    "Trống đồng Đông Sơn là hiện vật tiêu biểu của nền văn minh sông Hồng thời kỳ dựng nước, phản ánh trình độ đúc đồng tinh xảo của cư dân cổ.",
    "Cà phê Việt Nam đứng hàng đầu thế giới về sản lượng robusta, gắn liền với văn hóa cà phê phin quen thuộc tại các đô thị lẫn vùng nông thôn.",
    "Đảo Phú Quốc nằm trong vịnh Thái Lan, có hệ sinh thái rừng biển phong phú cùng nghề làm nước mắm truyền thống lâu đời.",
    "Chữ Quốc ngữ được hình thành từ thế kỷ mười bảy và dần trở thành chữ viết phổ thông, góp phần quan trọng vào phong trào truyền bá tri thức.",
    "Đồng bằng sông Cửu Long là vựa lúa và trái cây lớn nhất của Việt Nam, chịu ảnh hưởng trực tiếp từ chế độ thủy văn và biến đổi khí hậu.",
    "Làng gốm Bát Tràng bên bờ sông Hồng có truyền thống hàng trăm năm chế tác đồ gốm gia dụng và mỹ nghệ phục vụ trong nước lẫn xuất khẩu.",
]


def _extract_raw_text(row: dict[str, Any]) -> tuple[str, str, str, str]:
    """Support either TV2 candidates JSONL or generic text JSONL."""
    if "clean_prefix" in row and "continuation" in row:
        return (
            row["id"],
            row.get("document_id", row["id"]),
            row.get("source", "tv2"),
            row["clean_prefix"] + row["continuation"],
        )
    if "text" in row:
        rid = str(row.get("id", "item"))
        return rid, str(row.get("document_id", rid)), str(row.get("source", "jsonl")), row["text"]
    raise ValueError("Input JSONL rows must contain either (clean_prefix, continuation) or text")


def build_trial_manifest(
    *,
    model_id: str,
    revision: str,
    output_path: str | Path,
    input_jsonl: str | Path | None = None,
    limit: int = 16,
    max_sequence_tokens: int = 512,
    cache_dir: str | None = None,
    local_files_only: bool = False,
) -> dict[str, Any]:
    """Tokenize 8-16 real sequences with the pinned tokenizer into a Week 1 trial manifest."""
    from transformers import AutoTokenizer

    if not 8 <= limit <= 16:
        raise ValueError("Week 1 trial manifest requires between 8 and 16 sequences")

    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        revision=revision,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        trust_remote_code=False,
    )

    items: list[tuple[str, str, str, str]] = []
    if input_jsonl is not None:
        rows = read_jsonl(input_jsonl)[:limit]
        items = [_extract_raw_text(r) for r in rows]
        source_kind = str(input_jsonl)
    else:
        items = [
            (f"tv3-trial-{i:02d}", f"tv3-doc-{i:02d}", "tv3_builtin_vi", text)
            for i, text in enumerate(BUILTIN_TRIAL_PASSAGES[:limit], 1)
        ]
        source_kind = "builtin_vi_passages"

    if len(items) < 8:
        raise ValueError(f"Need at least 8 sequences for Week 1 trial, got {len(items)}")

    entries = []
    total_tokens = 0
    for item_id, doc_id, source, text in items:
        token_ids = list(tokenizer.encode(text, add_special_tokens=False))[:max_sequence_tokens]
        if not token_ids:
            raise ValueError(f"Empty tokenization for {item_id}")
        n = len(token_ids)
        total_tokens += n
        entries.append({
            "id": item_id,
            "document_id": doc_id,
            "source": source,
            "stratum": "trial",
            "variant": "clean",
            "candidate_sha256": digest({"id": item_id, "text": text}),
            "score": None,
            "prefix_tokens": max(1, n - 1),
            "original_tokens": n,
            "useful_tokens": n,
            "continuation_tokens_kept": 1 if n > 1 else 0,
            "token_ids": token_ids,
        })

    manifest = {
        "schema_version": 1,
        "method": "clean_random",
        "seed": 17,
        "synthetic_run": False,
        "trial_run": True,
        "trial_source": source_kind,
        "model": {
            "model_id": model_id,
            "revision": revision.lower(),
            "tokenizer_revision": revision.lower(),
        },
        "protocol_version": "tv3-trial-v1",
        "max_sequence_tokens": max_sequence_tokens,
        "token_budget": total_tokens,
        "token_totals": {
            "clean": total_tokens,
            "strip_diacritics": 0,
            "swap_adjacent": 0,
        },
        "entries": entries,
    }
    manifest["manifest_sha256"] = digest(manifest)
    write_json(output_path, manifest)
    return {
        "output": str(Path(output_path)),
        "sequences": len(entries),
        "total_tokens": total_tokens,
        "manifest_sha256": manifest["manifest_sha256"],
    }


def trial_from_selection(selection, output_path, *, limit=16, config_path=None):
    """Day-7 handoff: subset TV1 token IDs, never decode and re-tokenize x+t."""
    if limit not in (8, 12, 16):
        raise ValueError("Use 8, 12 or 16 sequences for a balanced trial subset")
    cfg = load_quant_config(config_path)
    parent, _ = load_and_validate_manifest(selection, cfg)
    counts = ({"clean": limit} if parent["method"] == "clean_random" else
              {"clean": limit // 2, "strip_diacritics": limit // 4, "swap_adjacent": limit // 4})
    entries = []
    for variant, count in counts.items():
        chosen = [e for e in parent["entries"] if e["variant"] == variant][:count]
        if len(chosen) != count:
            raise ValueError(f"Parent selection has too few {variant} entries for the trial")
        entries.extend(chosen)
    totals = {v: sum(e["useful_tokens"] for e in entries if e["variant"] == v)
              for v in ("clean", "strip_diacritics", "swap_adjacent")}
    manifest = {k: parent[k] for k in ("schema_version", "method", "seed", "model", "protocol_version",
                                      "score_run_id", "scores_sha256", "max_sequence_tokens")}
    manifest.update(trial_run=True, synthetic_run=False, trial_source="tv1_selection",
                    parent_manifest_sha256=parent["manifest_sha256"],
                    note="Small integration trial: sequence counts 50/25/25; actual token totals below. Not a 65,536-token production run.",
                    entries=entries, token_budget=sum(totals.values()), token_totals=totals)
    manifest["manifest_sha256"] = digest(manifest)
    write_json(output_path, manifest)
    return {"output": str(output_path), "sequences": len(entries), "total_tokens": sum(totals.values()),
            "manifest_sha256": manifest["manifest_sha256"]}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Create an 8-16 sequence Week 1 AWQ trial manifest")
    ap.add_argument("--input", help="Optional JSONL (e.g. data/tv2/pilot20.jsonl); uses built-in Vietnamese texts if omitted")
    ap.add_argument("--selection", help="Day-7 trial from a real TV1 production selection, preserving exact token IDs")
    ap.add_argument("--config", default=None)
    ap.add_argument("--output", required=True)
    ap.add_argument("--limit", type=int, default=16)
    ap.add_argument("--model-id", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--revision", default="989aa7980e4cf806f80c7fef2b1adb7bc71aa306")
    ap.add_argument("--max-seq-len", type=int, default=512)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--local-files-only", action="store_true")
    args = ap.parse_args(argv)
    if args.selection:
        if args.input:
            ap.error("--selection and --input are mutually exclusive")
        print(json.dumps(trial_from_selection(args.selection, args.output, limit=args.limit, config_path=args.config), indent=2))
        return
    summary = build_trial_manifest(
        model_id=args.model_id,
        revision=args.revision,
        output_path=args.output,
        input_jsonl=args.input,
        limit=args.limit,
        max_sequence_tokens=args.max_seq_len,
        cache_dir=args.cache_dir,
        local_files_only=args.local_files_only,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
