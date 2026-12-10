"""Build a clean Kaggle ZIP bundle for TV4 Week 1 (excludes caches, weights, and local outputs)."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    destination = root / "dist" / "vi-typo-calib-tv4.zip"
    destination.parent.mkdir(parents=True, exist_ok=True)

    files = [root / name for name in ("README.md", "pyproject.toml", "requirements-kaggle.txt", "examples/candidates20.jsonl") if (root / name).exists()]
    include_dirs = ("eval", "vi_typo_calib", "data/tv2", "tests")
    for rel in include_dirs:
        base = root / rel
        if not base.exists():
            continue
        for path in base.rglob("*"):
            if not path.is_file():
                continue
            if "__pycache__" in path.parts or path.suffix in (".pyc", ".pyo"):
                continue
            # Keep results dirs empty in source bundle (only .gitkeep)
            rel_posix = path.relative_to(root).as_posix()
            if rel_posix.startswith("eval/results/") and path.name != ".gitkeep":
                continue
            files.append(path)

    with ZipFile(destination, "w", compression=ZIP_DEFLATED) as archive:
        for path in sorted(set(files)):
            archive.write(path, "vi-typo-calib/" + path.relative_to(root).as_posix())
    with ZipFile(destination) as archive:
        broken = archive.testzip()
        if broken:
            raise RuntimeError(f"ZIP CRC check failed: {broken}")
    print(f"Created {destination} ({destination.stat().st_size:,} bytes, {len(set(files))} files)")


if __name__ == "__main__":
    main()
