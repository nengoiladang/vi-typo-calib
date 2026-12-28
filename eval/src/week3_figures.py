"""TV4 week 3 figures from verified test statistics and measured dev benchmarks."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

NAVY = "#172F47"
SLATE = "#455F73"
TEAL = "#00776B"
ORANGE = "#B45227"
BLUE = "#4066A0"
RULE = "#D5E1E6"
COLORS = [NAVY, BLUE, ORANGE, TEAL]
LABELS = ["Câu chuẩn", "Mất dấu", "Đảo ký tự"]
KINDS = ["clean", "strip_diacritics", "swap_adjacent"]


def num(x, digits=2, sign=False):
    if abs(x) < 0.5 * 10 ** -digits:
        x = 0
    return format(x, ("+" if sign else "") + f".{digits}f").replace(".", ",")


def chart(title, subtitle, height):
    fig = plt.figure(figsize=(11, height), dpi=210)
    fig.text(.01, 1-.28/height, title, color=NAVY, fontsize=17, weight="bold")
    fig.text(.01, 1-.60/height, subtitle, color=SLATE, fontsize=12)
    return fig


def save(fig, path):
    fig.savefig(path, facecolor="white", dpi=210)
    plt.close(fig)
    return path


def figures(results, stats):
    if (stats["split"] != "test" or not stats["matrix_complete"] or stats["synthetic_run"]
            or stats["contains_trial_runs"] or stats["common_3condition_items"] != 701):
        raise ValueError("Expected complete production test results")
    dest = results / "figures"
    dest.mkdir(exist_ok=True)
    files = []
    data = pd.read_csv(results / "accuracy.csv")
    common = data[data.subset == "common_3conditions"].set_index(["model", "condition"])
    fig = chart("Độ chính xác trên 701 câu chung", "Tập test  /  Đơn vị %  /  F chạy một lần. C, R, S lấy trung bình ba seed.", 3.65)
    for j, kind in enumerate(KINDS):
        ax = fig.add_axes([.047 + j * .327, .114, .256, .555])
        ax.set_title(LABELS[j], loc="left", fontsize=13, color=NAVY, weight="bold", pad=8)
        ax.set(xlim=(62, 76), ylim=(-.55, 3.55), xticks=[62, 66, 70, 74], yticks=[])
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=SLATE, length=0, pad=7, labelsize=10)
        ax.grid(axis="x", color=RULE, lw=.85)
        for i, model in enumerate("FCRS"):
            v = 100 * common.loc[(model, kind), "mean_accuracy"]
            y = 3-i
            ax.text(61.55, y, model, ha="right", va="center", fontsize=13, color=COLORS[i], weight="bold")
            ax.plot(v, y, "o", color=COLORS[i], ms=9)
            ax.text(v+.52, y, num(v), va="center", fontsize=12, color=COLORS[i], weight="bold",
                    bbox=dict(fc="white", ec="none", pad=.3))
    files.append(save(fig, dest / "fig1_accuracy_by_condition__test.png"))

    p = stats["paired"]
    lines = [("G   /   Hai lỗi", p["G"], TEAL)]
    for key, label, color in (("G_T", "S trừ R", TEAL), ("B_T", "B của S so với R", BLUE),
                              ("H2_D_C_minus_D_F", "D của C trừ D của F", ORANGE)):
        for kind, name in zip(KINDS[1:], LABELS[1:]):
            lines.append((f"{label}   /   {name.lower()}", p["by_error"][kind][key], color))
    fig = chart("Chênh lệch ghép cặp và khoảng tin cậy 95%",
                "Điểm phần trăm  /  5.000 lượt bootstrap theo đoạn văn  /  Đường dọc đánh dấu mức 0.", 4.72)
    ax = fig.add_axes([.365, .09, .302, .725])
    ax.set(xlim=(-2.7, 4.5), ylim=(-.6, 6.6), xticks=[-2, 0, 2, 4], yticks=[])
    ax.tick_params(colors=SLATE, length=0, pad=7, labelsize=11)
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", color=RULE)
    ax.axvline(0, color=SLATE, lw=1)
    for i, (label, metrics, c) in enumerate(lines):
        x, lo, hi = [100 * metrics[k] for k in ("point", "ci95_low", "ci95_high")]
        y = 6 - i
        weight = "bold" if i == 0 else "normal"
        ax.text(-1.175, y, label, transform=ax.get_yaxis_transform(), va="center", color=NAVY, fontsize=11.6, weight=weight)
        ax.plot([lo, hi], [y, y], color=c, lw=2.8, solid_capstyle="round")
        ax.scatter([x], [y], color=c, s=88, edgecolor="white", zorder=3)
        ax.text(1.07, y, num(x, sign=True), transform=ax.get_yaxis_transform(), va="center",
                color=c, fontsize=12, weight="bold")
        ax.text(1.33, y, f"{num(lo)} đến {num(hi)}", transform=ax.get_yaxis_transform(), va="center",
                color=SLATE, fontsize=11.4, weight=weight)
    files.append(save(fig, dest / "fig2_method_contrasts_ci95__test.png"))

    bench = pd.read_csv(results / "benchmark.csv").set_index("code").loc[["F", "C17", "R17", "S17"]]
    fig = chart("Chi phí suy luận trên Tesla T4", "20 câu dev cố định  /  Batch 1  /  3 lượt đo, sinh đủ 64 token cho mỗi câu.", 3.9)
    for j, (key, label, unit, digits) in enumerate([
            ("after_load_mib", "Sau nạp", "MiB", 0), ("peak_allocated_mib", "Đỉnh khi sinh", "MiB", 0),
            ("ttft_ms", "Token đầu", "ms", 1), ("decode_tok_s", "Tốc độ sinh", "token/giây", 2)]):
        ax = fig.add_axes([.066 + j*.237, .09, .217, .52])
        ax.set(xlim=(0, 1.53 * max(bench[key])), ylim=(-.5, 3.5))
        ax.set_axis_off()
        ax.text(0, 1.23, label, transform=ax.transAxes, color=NAVY, weight="bold", fontsize=12.5)
        ax.text(0, 1.08, unit, transform=ax.transAxes, color=SLATE, fontsize=11)
        for i, (model, x) in enumerate(bench[key].items()):
            ax.barh(3-i, x, height=.39, color=COLORS[i])
            if j == 0:
                ax.text(-.06, 3-i, model, ha="right", va="center", color=COLORS[i], weight="bold",
                        transform=ax.get_yaxis_transform(), fontsize=12)
            ax.text(x + max(bench[key])*.046, 3-i, num(x, digits), va="center", color=NAVY, fontsize=11.3)
    files.append(save(fig, dest / "fig3_cost_and_resources__dev.png"))
    return files
