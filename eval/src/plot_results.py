"""Generate the 3 required project figures (trial on dev in Week 2; final on test in Week 3).

Every plotted value is read from saved bootstrap JSON, benchmark JSON, or run metadata logs,
and all source file SHA-256 digests are recorded in figure_manifest__<split>.json.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.src.data_belebele import CONDITIONS  # noqa: E402
from vi_typo_calib.data import file_digest, write_json  # noqa: E402

CONDITION_LABELS = {
    "clean": "Chuẩn\n(clean)",
    "strip_diacritics": "Bỏ dấu\n(strip_diacritics)",
    "swap_adjacent": "Lỗi gõ\n(swap_adjacent)",
}
METHOD_ORDER = ("fp16", "clean_random", "mixed_random", "mixed_sensitive")
METHOD_LABELS = {
    "fp16": "FP16 (tham chiếu)",
    "clean_random": "AWQ: Chuẩn ngẫu nhiên",
    "mixed_random": "AWQ: Hỗn hợp ngẫu nhiên",
    "mixed_sensitive": "AWQ: Hỗn hợp theo độ nhạy",
}
METHOD_COLORS = {
    "fp16": "#2b3a4a",
    "clean_random": "#5b8fd9",
    "mixed_random": "#e69f00",
    "mixed_sensitive": "#009e73",
}


def _status_tag(bootstrap_rep: dict[str, Any]) -> str:
    parts = [bootstrap_rep["split"].upper()]
    if bootstrap_rep.get("synthetic_run"):
        parts.append("SMOKE TEST - KHÔNG PHẢI KẾT QUẢ THẬT")
    elif bootstrap_rep["split"] == "dev":
        parts.append("kiểm tra trước khi chấm test")
    if not bootstrap_rep.get("parquet_sha_matches", True):
        parts.append("HISTORICAL PARQUET")
    if not bootstrap_rep.get("matrix_complete", False):
        parts.append(f"{bootstrap_rep['n_runs_loaded']}/{bootstrap_rep['expected_full_matrix_runs']} RUNS")
    return " | ".join(parts)


def plot_fig1_accuracy(bootstrap_rep: dict[str, Any], out_path: Path) -> None:
    desc = bootstrap_rep["per_condition_all"]["descriptive"]
    by_mc = {(d["method"], d["condition"]): d for d in desc}
    methods_present = [m for m in METHOD_ORDER if any((m, c) in by_mc for c in CONDITIONS)]

    fig, ax = plt.subplots(figsize=(9.2, 5.2), dpi=160)
    x = np.arange(len(CONDITIONS))
    n_m = max(1, len(methods_present))
    width = min(0.20, 0.72 / n_m)
    offsets = (np.arange(n_m) - (n_m - 1) / 2.0) * (width + 0.02)

    for idx, method in enumerate(methods_present):
        means, errs = [], []
        for cond in CONDITIONS:
            rec = by_mc.get((method, cond))
            means.append(rec["mean_accuracy"] * 100.0 if rec else np.nan)
            errs.append(rec["std_accuracy"] * 100.0 if (rec and rec["n_seeds"] >= 2) else 0.0)
        bars = ax.bar(
            x + offsets[idx],
            means,
            width=width,
            yerr=errs if any(e > 0 for e in errs) else None,
            capsize=3,
            label=METHOD_LABELS.get(method, method),
            color=METHOD_COLORS.get(method, "#666666"),
            edgecolor="black",
            linewidth=0.6,
            alpha=0.9,
        )
        # Overlay individual seed dots for quantized runs
        for c_i, cond in enumerate(CONDITIONS):
            rec = by_mc.get((method, cond))
            if rec and rec["n_seeds"] >= 2:
                seed_vals = [v * 100.0 for v in rec["per_seed_accuracy"].values()]
                jitter = np.linspace(-width * 0.22, width * 0.22, len(seed_vals))
                ax.scatter(
                    np.full(len(seed_vals), x[c_i] + offsets[idx]) + jitter,
                    seed_vals,
                    color="black",
                    s=14,
                    zorder=5,
                    alpha=0.75,
                )
        for bar, val, err in zip(bars, means, errs):
            if not np.isnan(val):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    val + err + 1.8,
                    f"{val:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

    ax.axhline(25.0, color="#b22222", linestyle="--", linewidth=1.0, label="Ngẫu nhiên (25%)")
    ax.set_xticks(x)
    ax.set_xticklabels([CONDITION_LABELS[c] for c in CONDITIONS], fontsize=10)
    ax.set_ylabel("Accuracy (%)", fontsize=10.5)
    ax.set_ylim(0, 105)
    ax.grid(axis="y", linestyle=":", alpha=0.55)
    subtitle = _status_tag(bootstrap_rep)
    if len(methods_present) == 1 and methods_present[0] == "fp16":
        subtitle += " — Chờ 9 checkpoint 4-bit của TV3"
    ax.set_title(f"Độ chính xác đọc hiểu Belebele theo điều kiện đầu vào\n[{subtitle}] · Chấm đen là từng seed, thanh sai số là ±1 SD", fontsize=11.5)
    ax.legend(loc="upper center", ncol=3, fontsize=8.2, frameon=False)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_fig2_contrasts(bootstrap_rep: dict[str, Any], out_path: Path) -> None:
    contrasts = bootstrap_rep["per_condition_all"]["contrasts"]
    wanted = [
        ("S_minus_R", "S − R (chọn theo độ nhạy)", "#009e73", -0.10),
        ("R_minus_C", "R − C (pha dữ liệu lỗi)", "#e69f00", +0.10),
    ]
    legacy = {"RQ3_primary": "S_minus_R", "RQ2_noisy_vs_clean_calib": "R_minus_C"}
    by_id_cond = {(legacy.get(c["contrast_id"], c["contrast_id"]), c["condition"]): c for c in contrasts}
    gain = bootstrap_rep.get("paired", {}).get("G")
    if gain:
        rows = [("G  ·  S − R trên hai lỗi", gain, "#00785b")]
        for key, label, color in (("G_T", "S − R", "#00785b"), ("B_T", "D_R − D_S", "#3477aa"),
                                  ("H2_D_C_minus_D_F", "D_C − D_F", "#ae5b12"),
                                  ("D_C_minus_D_R", "D_C − D_R", "#75529a")):
            for kind, error in (("strip_diacritics", "bỏ dấu"), ("swap_adjacent", "đảo ký tự")):
                rows.append((f"{label}  ·  {error}", bootstrap_rep["paired"]["by_error"][kind][key], color))
        fig, ax = plt.subplots(figsize=(10.2, 5.4), dpi=160)
        ax.axhspan(-.45, .45, color="#e6f4ef")
        ax.axvline(0, color="#586472", linestyle="--", linewidth=1)
        for y, (_, rec, color) in enumerate(rows):
            p, low, high = [rec[k]*100 for k in ("point", "ci95_low", "ci95_high")]
            ax.hlines(y, low, high, color=color, lw=2)
            ax.scatter([p], [y], color=color, s=45, zorder=3)
            seed_vals = np.array(list(rec["per_seed"].values())) * 100
            ax.scatter(seed_vals, [y + .16] * len(seed_vals), s=14, color=color, alpha=.55)
            ax.text(1.02, y, f"{p:+.2f}   [{low:+.2f}, {high:+.2f}]", va="center",
                    transform=ax.get_yaxis_transform(), fontsize=9, color=color)
        ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=9)
        ax.invert_yaxis()
        ax.set_xlabel("Điểm phần trăm   ·   Đường ngang là CI 95%   ·   Chấm nhỏ là từng seed", fontsize=9)
        ax.set_title(f"Chênh lệch ghép cặp theo đoạn văn   ·   {bootstrap_rep['split'].upper()}", pad=12)
        ax.grid(axis="x", alpha=.2)
        ax.spines[["top", "right", "left"]].set_visible(False)
        fig.subplots_adjust(left=.23, right=.78, bottom=.14, top=.9)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path)
        plt.close(fig)
        return
    categories = CONDITIONS

    fig, ax = plt.subplots(figsize=(8.8, 5.0), dpi=160)
    x = np.arange(len(categories))
    plotted_any = False

    for cid, label, color, dx in wanted:
        pts, low_err, high_err, xs = [], [], [], []
        for idx, cond in enumerate(categories):
            rec = by_id_cond.get((cid, cond))
            if not rec:
                continue
            p = rec["point"] * 100.0
            lo = rec["ci95_low"] * 100.0
            hi = rec["ci95_high"] * 100.0
            xs.append(x[idx] + dx)
            pts.append(p)
            low_err.append(max(0.0, p - lo))
            high_err.append(max(0.0, hi - p))
            # Individual seed differences
            if rec.get("per_seed") and len(rec["per_seed"]) >= 2:
                svals = [v * 100.0 for v in rec["per_seed"].values()]
                ax.scatter(np.full(len(svals), x[idx] + dx), svals, color=color, alpha=0.45, s=18, zorder=4)
        if xs:
            plotted_any = True
            ax.errorbar(
                xs,
                pts,
                yerr=[low_err, high_err],
                fmt="o",
                color=color,
                ecolor=color,
                elinewidth=2.0,
                capsize=5,
                markersize=7,
                label=label,
                zorder=5,
            )
            for xv, pv in zip(xs, pts):
                ax.text(xv, pv + 0.35, f"{pv:+.2f}pp", ha="center", va="bottom", fontsize=8)

    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([CONDITION_LABELS.get(c, "G\n(hai lỗi)") for c in categories], fontsize=10)
    ax.set_ylabel("Chênh lệch Accuracy Δ (điểm phần trăm, CI 95%)", fontsize=10)
    ax.grid(axis="y", linestyle=":", alpha=0.55)
    if not plotted_any:
        ax.set_ylim(-10, 10)
        ax.text(
            0.5, 0.5,
            "Chưa có cặp checkpoint 4-bit để tính chênh lệch RQ2 / RQ3\n(Chờ TV3 bàn giao checkpoint AWQ)",
            transform=ax.transAxes, ha="center", va="center", fontsize=11,
            bbox={"boxstyle": "round,pad=0.5", "facecolor": "#fff8dc", "edgecolor": "#cc9900"},
        )
    else:
        ax.legend(loc="best", fontsize=8.8, framealpha=0.92)

    ax.set_title(
        f"Biểu đồ 2: Chênh lệch trung bình qua seed & Paired Cluster Bootstrap CI 95%\n[{_status_tag(bootstrap_rep)}]",
        fontsize=11.2,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_fig3_cost_and_resources(
    *,
    bench_dir: Path,
    results_dir: Path,
    split: str,
    include_smoke: bool,
    tv1_score_run: Path | None,
    tv3_progress: Path | None,
    out_path: Path,
) -> list[Path]:
    """Plot VRAM, inference TTFT/decode speed, and preparation/eval wall-time from saved logs."""
    consumed: list[Path] = []
    if tv3_progress and tv3_progress.is_file() and split == "dev" and not include_smoke:
        progress = json.loads(tv3_progress.read_text(encoding="utf-8"))
        runs = progress["runs"]
        if progress.get("status") == "complete" and len(runs) == 9 and "quant_seconds" in runs[0]:
            consumed.append(tv3_progress)
            y = np.arange(len(runs))
            fig, axes = plt.subplots(1, 3, figsize=(11, 5), dpi=155, sharey=True)
            axes[0].set_yticks(y, [r["code"] for r in runs])
            axes[0].invert_yaxis()
            for ax, key, unit, label in zip(axes, ("quant_seconds", "dev_seconds", "peak_mib"),
                    (60, 60, 1024), ("AWQ (phút)", "Chấm ba điều kiện (phút)", "VRAM đỉnh khi AWQ (GiB)")):
                vals = [r[key]/unit for r in runs]
                bars = ax.barh(y, vals, height=.58, color=[METHOD_COLORS[m] for m in METHOD_ORDER[1:]]*3)
                ax.bar_label(bars, fmt="%.2f", padding=4, fontsize=8.5)
                ax.set_xlim(0, max(vals)*1.25)
                ax.set_title(label, fontsize=10)
                ax.grid(axis="x", alpha=.2)
                ax.spines[["top", "right", "left"]].set_visible(False)
            note = f"Tổng AWQ {sum(r['quant_seconds'] for r in runs)/3600:.2f} giờ   ·   Tổng chấm dev AWQ {sum(r['dev_seconds'] for r in runs)/60:.1f} phút"
            if tv1_score_run and tv1_score_run.is_file():
                score = json.loads(tv1_score_run.read_text(encoding="utf-8"))
                if score["synthetic_run"] is False and score["status"] == "complete":
                    consumed.append(tv1_score_run)
                    note += f"   ·   Chấm điểm nhạy một lần {sum(s['scoring_seconds'] for s in score['sessions'])/60:.2f} phút"
            fig.suptitle(f"Chi phí của chín checkpoint trên {runs[0]['gpu']}   ·   DEV", fontsize=13)
            fig.text(.5, .025, note, ha="center", fontsize=9)
            fig.tight_layout(rect=(0, .065, 1, .97))
            out_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out_path)
            plt.close(fig)
            return consumed
    bench_records: dict[str, dict[str, Any]] = {}
    if bench_dir.exists():
        for bp in sorted(bench_dir.glob("bench__*.json")):
            if bp.name.endswith("__smoke.json") != bool(include_smoke):
                continue
            data = json.loads(bp.read_text(encoding="utf-8"))
            bench_records[str(data["config_id"])] = data
            consumed.append(bp)

    # Week 3: do not put milliseconds and tokens/second on a shared value axis.
    if split == "test" and not include_smoke and set(bench_records) == set(METHOD_ORDER):
        ordered = [bench_records[m] for m in METHOD_ORDER]
        forced = [m["modes"]["forced"] for m in ordered]
        metrics = [
            ("VRAM sau nạp (GiB)", [m["vram_after_load_mb"] / 1024 for m in ordered]),
            ("VRAM đỉnh (GiB)", [f["peak_allocated_mb"] / 1024 for f in forced]),
            ("Độ trễ token đầu (ms)", [statistics.mean(r["ttft_ms_mean"] for r in f["runs"]) for f in forced]),
            ("Tốc độ sau token đầu (token/s)",
             [statistics.mean(r["decode_tok_per_s"] for r in f["runs"]) for f in forced]),
        ]
        fig, axes = plt.subplots(1, 4, sharey=True, figsize=(12, 4), dpi=160)
        for ax, (title, values) in zip(axes, metrics):
            bars = ax.barh(range(4), values, color=[METHOD_COLORS[m] for m in METHOD_ORDER], height=.56)
            ax.set_yticks(range(4), ["F", "C17", "R17", "S17"])
            ax.set_xlim(0, max(values) * 1.4)
            ax.set_title(title, fontsize=10)
            ax.bar_label(bars, fmt="%.2f", padding=4, fontsize=9)
            ax.spines[["top", "right", "left"]].set_visible(False)
        axes[0].invert_yaxis()
        fig.suptitle(f"Chi phí suy luận trên {ordered[0]['gpu']} với 20 prompt dev cố định")
        note = "3 lượt đo, mỗi prompt sinh 64 token."
        if tv3_progress and tv1_score_run and tv3_progress.is_file() and tv1_score_run.is_file():
            consumed.extend([tv3_progress, tv1_score_run])
            runs = json.loads(tv3_progress.read_bytes())["runs"]
            sessions = json.loads(tv1_score_run.read_bytes())["sessions"]
            note += (f" Chấm độ nhạy một lần mất {sum(s['scoring_seconds'] for s in sessions)/60:.2f} phút."
                     f" Tổng thời gian AWQ cho 9 checkpoint là {sum(r['quant_seconds'] for r in runs)/3600:.2f} giờ.")
        fig.text(.5, .035, note, ha="center", fontsize=9)
        fig.tight_layout(rect=(0, .08, 1, .97))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path)
        plt.close(fig)
        return consumed

    eval_wall_by_method: dict[str, float] = {}
    if results_dir.exists():
        for mp in sorted(results_dir.glob("*.meta.json")):
            if mp.name.endswith("__smoke.meta.json") != bool(include_smoke):
                continue
            m = json.loads(mp.read_text(encoding="utf-8"))
            if m.get("split") == split and m.get("status") == "complete" and m.get("elapsed_seconds") is not None:
                cid = str(m["config_id"])
                eval_wall_by_method[cid] = eval_wall_by_method.get(cid, 0.0) + float(m["elapsed_seconds"])
                consumed.append(mp)

    prep_times: dict[str, float] = {}
    if tv1_score_run and tv1_score_run.is_file():
        srun = json.loads(tv1_score_run.read_text(encoding="utf-8"))
        if bool(srun.get("synthetic_run")) == bool(include_smoke):
            sec = sum(float(sess.get("scoring_seconds", 0.0)) for sess in srun.get("sessions", []))
            prep_times["TV1 chấm nhạy"] = sec
            consumed.append(tv1_score_run)
    if tv3_progress and tv3_progress.is_file():
        prog = json.loads(tv3_progress.read_text(encoding="utf-8"))
        q_sec = sum(float(r.get("quantization_seconds") or 0.0) for r in prog.get("runs", []) if r.get("status") == "complete")
        if q_sec > 0:
            prep_times["TV3 AWQ (tổng)"] = q_sec
            consumed.append(tv3_progress)
    for cid, sec in sorted(eval_wall_by_method.items()):
        prep_times[f"TV4 chấm {cid}"] = sec

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.4), dpi=160)
    ordered_bench = [m for m in METHOD_ORDER if m in bench_records] + [m for m in bench_records if m not in METHOD_ORDER]

    # Panel A: Peak VRAM
    ax0 = axes[0]
    if ordered_bench and any(bench_records[m]["modes"]["forced"].get("peak_allocated_mb") is not None for m in ordered_bench):
        labels_a = [m for m in ordered_bench]
        after = [bench_records[m].get("vram_after_load_mb") or 0.0 for m in ordered_bench]
        peak = [bench_records[m]["modes"]["forced"].get("peak_allocated_mb") or 0.0 for m in ordered_bench]
        xa = np.arange(len(labels_a))
        ax0.bar(xa - 0.16, after, width=0.30, label="Sau nạp", color="#7aa6c2", edgecolor="black", linewidth=0.5)
        ax0.bar(xa + 0.16, peak, width=0.30, label="Peak allocated", color="#2b5c8f", edgecolor="black", linewidth=0.5)
        ax0.set_xticks(xa)
        ax0.set_xticklabels(labels_a, rotation=18, fontsize=8.5)
        ax0.legend(fontsize=8)
    else:
        ax0.text(0.5, 0.5, "VRAM GPU: chưa có log CUDA\n(hoặc chạy smoke CPU)", ha="center", va="center", transform=ax0.transAxes, fontsize=9.5)
    ax0.set_title("A. Bộ nhớ GPU (MB)", fontsize=10.5)
    ax0.set_ylabel("MB")
    ax0.grid(axis="y", linestyle=":", alpha=0.55)

    # Panel B: TTFT & Forced Decode tok/s
    ax1 = axes[1]
    if ordered_bench:
        xb = np.arange(len(ordered_bench))
        ttfts = [statistics.mean(r["ttft_ms_mean"] for r in bench_records[m]["modes"]["forced"]["runs"]) for m in ordered_bench]
        decs = [
            statistics.mean(r["decode_tok_per_s"] for r in bench_records[m]["modes"]["forced"]["runs"] if r["decode_tok_per_s"])
            for m in ordered_bench
        ]
        ax1.bar(xb - 0.16, ttfts, width=0.30, label="TTFT (ms)", color="#e69f00", edgecolor="black", linewidth=0.5)
        ax1.bar(xb + 0.16, decs, width=0.30, label="Decode (tok/s, 64 tok)", color="#009e73", edgecolor="black", linewidth=0.5)
        ax1.set_xticks(xb)
        ax1.set_xticklabels(ordered_bench, rotation=18, fontsize=8.5)
        ax1.legend(fontsize=8)
    else:
        ax1.text(0.5, 0.5, "Chưa có file bench__*.json", ha="center", va="center", transform=ax1.transAxes, fontsize=9.5)
    ax1.set_title("B. Độ trễ TTFT & Tốc độ sinh", fontsize=10.5)
    ax1.grid(axis="y", linestyle=":", alpha=0.55)

    # Panel C: Preparation & Evaluation wall-time
    ax2 = axes[2]
    if prep_times:
        names = list(prep_times.keys())
        vals = [prep_times[k] for k in names]
        yc = np.arange(len(names))
        ax2.barh(yc, vals, color="#5b8fd9", edgecolor="black", linewidth=0.5)
        ax2.set_yticks(yc)
        ax2.set_yticklabels(names, fontsize=8.5)
        ax2.set_xlabel("Giây (s)")
        if not (tv1_score_run and tv1_score_run.is_file()) or not (tv3_progress and tv3_progress.is_file()):
            ax2.set_title("C. Thời gian chạy (chờ thêm log TV1/TV3)", fontsize=10)
        else:
            ax2.set_title("C. Thời gian chuẩn bị & đánh giá (s)", fontsize=10.5)
    else:
        ax2.text(0.5, 0.5, "Chưa có log thời gian", ha="center", va="center", transform=ax2.transAxes, fontsize=9.5)
        ax2.set_title("C. Thời gian chuẩn bị & đánh giá", fontsize=10.5)
    ax2.grid(axis="x", linestyle=":", alpha=0.55)

    tag = "SMOKE CPU" if include_smoke else f"{split.upper()}"
    fig.suptitle(f"Biểu đồ 3: Chi phí chuẩn bị và tài nguyên triển khai [{tag}]", fontsize=11.8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return consumed


def generate_figures(
    bootstrap_json: str | Path,
    *,
    bench_dir: str | Path,
    results_dir: str | Path,
    out_dir: str | Path,
    tv1_score_run: str | Path | None = None,
    tv3_progress: str | Path | None = None,
) -> dict[str, Any]:
    bpath = Path(bootstrap_json)
    rep = json.loads(bpath.read_text(encoding="utf-8"))
    split = str(rep["split"])
    smoke = bool(rep.get("synthetic_run", False))
    suffix = f"__{split}" + ("__smoke" if smoke else "")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    f1 = out / f"fig1_accuracy_by_condition{suffix}.png"
    f2 = out / f"fig2_method_contrasts_ci95{suffix}.png"
    f3 = out / f"fig3_cost_and_resources{suffix}.png"

    plot_fig1_accuracy(rep, f1)
    plot_fig2_contrasts(rep, f2)
    extra_sources = plot_fig3_cost_and_resources(
        bench_dir=Path(bench_dir),
        results_dir=Path(results_dir),
        split=split,
        include_smoke=smoke,
        tv1_score_run=Path(tv1_score_run) if tv1_score_run else None,
        tv3_progress=Path(tv3_progress) if tv3_progress else None,
        out_path=f3,
    )

    def _rel(p: Path) -> str:
        return p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else p.as_posix()

    all_sources = sorted({bpath, *extra_sources}, key=lambda p: p.as_posix())
    manifest = {
        "schema_version": 1,
        "split": split,
        "synthetic_run": smoke,
        "matrix_complete": rep.get("matrix_complete"),
        "parquet_sha_matches": rep.get("parquet_sha_matches"),
        "figures": {
            "fig1_accuracy_by_condition": {"path": _rel(f1), "sha256": file_digest(f1)},
            "fig2_method_contrasts_ci95": {"path": _rel(f2), "sha256": file_digest(f2)},
            "fig3_cost_and_resources": {"path": _rel(f3), "sha256": file_digest(f3)},
        },
        "source_files_sha256": {_rel(p): file_digest(p) for p in all_sources},
    }
    mpath = out / f"figure_manifest{suffix}.json"
    write_json(mpath, manifest)
    return manifest


def main(argv: list[str] | None = None) -> dict[str, Any]:
    ap = argparse.ArgumentParser(description="Render the 3 trial/final figures with full log provenance.")
    ap.add_argument("--bootstrap-json", default=str(ROOT / "eval" / "results" / "stats" / "bootstrap__dev.json"))
    ap.add_argument("--bench-dir", default=str(ROOT / "eval" / "results" / "bench"))
    ap.add_argument("--results-dir", default=None)
    ap.add_argument("--tv1-score-run", default=None, help="Optional TV1 scoring run.json path")
    ap.add_argument("--tv3-progress", default=None, help="Optional TV3 progress_manifest.json path")
    ap.add_argument("--out-dir", default=str(ROOT / "eval" / "results" / "figures"))
    args = ap.parse_args(argv)

    if args.results_dir:
        res_dir = Path(args.results_dir)
    else:
        cur_dir = ROOT / "eval" / "results" / "current" / "per_item"
        res_dir = cur_dir if any(cur_dir.glob("*.meta.json")) else (ROOT / "eval" / "results" / "per_item")

    manifest = generate_figures(
        args.bootstrap_json,
        bench_dir=args.bench_dir,
        results_dir=res_dir,
        out_dir=args.out_dir,
        tv1_score_run=args.tv1_score_run,
        tv3_progress=args.tv3_progress,
    )
    print(json.dumps({
        "split": manifest["split"],
        "synthetic_run": manifest["synthetic_run"],
        "figures": list(manifest["figures"].keys()),
        "out_dir": args.out_dir,
    }, ensure_ascii=False))
    return manifest


if __name__ == "__main__":
    main()
