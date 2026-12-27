"""Use the shared packer for either TV4 Kaggle notebook."""
import argparse
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.build_week1_bundle import build_bundle


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--week2", action="store_true", help="Use the Week 2 notebook's ZIP name")
    suffix = "-week2" if parser.parse_args().week2 else ""
    build_bundle(ROOT / "dist" / f"vi-typo-calib-tv4{suffix}.zip")
