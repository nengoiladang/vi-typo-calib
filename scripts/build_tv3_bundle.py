"""Build a clean Kaggle code bundle for TV3 without caches, git history, or private datasets."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    destination = root / "dist" / "vi-typo-calib-tv3.zip"
    destination.parent.mkdir(parents=True, exist_ok=True)
    files = [
        root / name
        for name in ("README.md", "pyproject.toml", "requirements-kaggle.txt", "requirements-tv3-kaggle.txt")
        if (root / name).is_file()
    ]
    for name in ("vi_typo_calib", "quant", "configs", "docs", "examples", "notebooks", "scripts", "tests"):
        folder = root / name
        if not folder.exists():
            continue
        files.extend(
            path
            for path in folder.rglob("*")
            if path.is_file() and "__pycache__" not in path.parts and path.suffix not in (".pyc", ".pyo")
        )
    with ZipFile(destination, "w", compression=ZIP_DEFLATED) as archive:
        for path in sorted(files):
            archive.write(path, "vi-typo-calib/" + path.relative_to(root).as_posix())
    with ZipFile(destination) as archive:
        broken = archive.testzip()
        if broken:
            raise RuntimeError(f"ZIP CRC check failed: {broken}")
    print(f"Created {destination} ({destination.stat().st_size:,} bytes, {len(files)} files)")


if __name__ == "__main__":
    main()
