"""One allowlist for the merged TV1-TV4 project; includes fixtures needed by every CPU test."""

import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
DIRECTORIES = ("vi_typo_calib", "quant", "eval", "configs", "data/tv1", "data/tv2", "docs", "examples", "notebooks", "scripts", "tests")

# TV4 CPU tests need the original FP16 dev runs. Keep new runs, test predictions
# and other generated results out of the source bundle.
DEV_FIXTURES = {
    f"eval/results/per_item/fp16__seed-0__{condition}__dev.{ext}"
    for condition in ("clean", "strip_diacritics", "swap_adjacent")
    for ext in ("jsonl", "meta.json", "csv")
}


def build_bundle(destination=None):
    destination = Path(destination or ROOT / "dist" / "vi-typo-calib-week1.zip")
    files = [ROOT / n for n in ("PLAN.md", "README.md", "pyproject.toml", "requirements-kaggle.txt", "requirements-tv3-kaggle.txt")
             if (ROOT / n).is_file()]
    for member in ("tv3", "tv4"):
        groups = ROOT / "data" / member / "behavioral.jsonl"
        if groups.is_file():
            files.append(groups)
    for name in DIRECTORIES:
        for path in (ROOT / name).rglob("*"):
            if not path.is_file() or any(p in ("__pycache__", ".ipynb_checkpoints", "archive") for p in path.relative_to(ROOT).parts):
                continue
            if path.suffix in (".pyc", ".pyo", ".safetensors", ".bin"):
                continue
            rel = path.relative_to(ROOT).as_posix()
            if rel.startswith("eval/results/") and path.name != ".gitkeep" and rel not in DEV_FIXTURES:
                continue
            files.append(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(destination, "w", compression=ZIP_DEFLATED) as archive:
        for path in sorted(set(files)):
            name = "vi-typo-calib/" + path.relative_to(ROOT).as_posix()
            if path.suffix != ".ipynb":
                archive.write(path, name)
                continue
            # Keep the original Kaggle evidence intact. Ship clean executable copies.
            notebook = json.loads(path.read_text(encoding="utf-8"))
            for cell in notebook["cells"]:
                if cell["cell_type"] == "code":
                    cell["outputs"] = []
                    cell["execution_count"] = None
            archive.writestr(name, json.dumps(notebook, ensure_ascii=False, indent=1) + "\n")
    with ZipFile(destination) as archive:
        if archive.testzip():
            raise RuntimeError("ZIP CRC check failed")
    print(f"Created {destination} ({destination.stat().st_size:,} bytes, {len(set(files))} files)")
    return destination


if __name__ == "__main__":
    build_bundle()
