"""Batch/padding invariance check on the first N dev items (clean condition).

Compares batch_size 1 vs 8 (left padding) and left vs right padding at batch 8. Raw numbers go to
eval/results/diagnostics/batch_invariance__<config>.json; qa/batch_invariance.md is rendered by report_week1.py.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.src.data_belebele import check_dataset, load_split  # noqa: E402
from eval.src.prompt import LABELS, compute_prompt_hash, load_config  # noqa: E402
from eval.src.scoring import score_items  # noqa: E402
from vi_typo_calib.data import write_json  # noqa: E402


def compare(a: list[dict], b: list[dict]) -> dict:
    assert [r["item_id"] for r in a] == [r["item_id"] for r in b]
    diffs = [abs(x[f"logp_{l}"] - y[f"logp_{l}"]) for x, y in zip(a, b) for l in LABELS]
    changed = sum(x["pred"] != y["pred"] for x, y in zip(a, b))
    return {"max_abs_dlogp": max(diffs), "mean_abs_dlogp": sum(diffs) / len(diffs),
            "pred_changed": int(changed), "n_items": len(a)}


def run_check(items, model, tok, cfg, device, config_id: str, sizes=(1, 8)) -> dict:
    ph = compute_prompt_hash(cfg)
    kw = dict(device=device, prompt_hash=ph, config_id=config_id, seed=0, condition="clean")
    small = score_items(items, model, tok, cfg, batch_size=sizes[0], side="left", **kw)
    large = score_items(items, model, tok, cfg, batch_size=sizes[1], side="left", **kw)
    right = score_items(items, model, tok, cfg, batch_size=sizes[1], side="right", **kw)
    return {"batch_sizes": list(sizes), "n_items": len(items),
            "batch_1_vs_8_left": compare(small, large),
            "left_vs_right_padding_batch8": compare(large, right),
            "padding_side_main": "left", "prompt_hash": ph,
            "accuracy_batch1": sum(r["correct"] for r in small) / len(small)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config_id", default="fp16")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--config", default=str(ROOT / "eval" / "config" / "eval.yaml"))
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out-dir", default=str(ROOT / "eval" / "results" / "diagnostics"))
    args = ap.parse_args()
    cfg = load_config(args.config)
    n = args.n or cfg["evaluation"]["batch_invariance_items"]
    parquet = args.dataset or ROOT / cfg["data"]["parquet"]
    check_dataset(parquet, ROOT / cfg["data"]["tv2_dir"])
    items = load_split(parquet, "dev", "clean", n)
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    if args.smoke:
        from eval.src.smoke_backend import make_smoke_backend
        tok, model, meta = make_smoke_backend(items, cfg)
        device = "cpu"
    else:
        from eval.src.run_eval import load_model
        tok, model, meta = load_model(cfg, args.config_id, args.checkpoint, device)
    result = run_check(items, model, tok, cfg, device, args.config_id, tuple(cfg["evaluation"]["batch_invariance_sizes"]))
    result.update(model_id=meta["model_id"], model_revision=meta["model_revision"], dtype=meta["dtype"],
                  device=device, gpu=torch.cuda.get_device_name(device) if device.startswith("cuda") else "CPU",
                  synthetic_run=meta["synthetic_run"], torch=torch.__version__)
    out = Path(args.out_dir) / f"batch_invariance__{args.config_id}{'__smoke' if args.smoke else ''}.json"
    write_json(out, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
