"""One allowlist for the merged TV1-TV4 project; includes fixtures needed by every CPU test."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
DIRECTORIES = ("vi_typo_calib", "quant", "eval", "configs", "data/tv1", "data/tv2", "data/tv3", "data/tv4", "docs", "examples", "notebooks", "scripts", "tests")


def build_bundle(destination=None):
    destination = Path(destination or ROOT / "dist" / "vi-typo-calib-week1.zip")
    files = [ROOT / n for n in ("PLAN.md", "README.md", "pyproject.toml", "requirements-kaggle.txt", "requirements-tv3-kaggle.txt")
             if (ROOT / n).is_file()]
    for name in DIRECTORIES:
        for path in (ROOT / name).rglob("*"):
            if not path.is_file() or any(p in ("__pycache__", ".ipynb_checkpoints", "archive") for p in path.relative_to(ROOT).parts):
                continue
            if path.suffix in (".pyc", ".pyo", ".safetensors", ".bin"):
                continue
            if path.relative_to(ROOT).as_posix().startswith("eval/results/") and path.name != ".gitkeep":
                continue
            files.append(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(destination, "w", compression=ZIP_DEFLATED) as archive:
        for path in sorted(set(files)):
            archive.write(path, "vi-typo-calib/" + path.relative_to(ROOT).as_posix())
    with ZipFile(destination) as archive:
        if archive.testzip():
            raise RuntimeError("ZIP CRC check failed")
    print(f"Created {destination} ({destination.stat().st_size:,} bytes, {len(set(files))} files)")
    return destination


if __name__ == "__main__":
    build_bundle()
