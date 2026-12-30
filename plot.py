"""Draw the two report figures from the saved experiment outputs."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import fontManager
import numpy as np

fonts = {f.name for f in fontManager.ttflist}
chinese = next((f for f in ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "PingFang SC"]
                if f in fonts), None)
plt.rcParams.update({"font.family": chinese or "DejaVu Sans", "font.size": 10,
                     "axes.unicode_minus": False, "text.color": "#172e3c",
                     "axes.labelcolor": "#172e3c", "xtick.color": "#243d4c",
                     "ytick.color": "#243d4c"})
blue, warm = "#155880", "#b14622"


def confusion(report, out):
    labels = ["负面", "中性", "正面"] if chinese else ["Neg.", "Neu.", "Pos."]
    titles = ["仅文本", "图文融合"] if chinese else ["Text only", "Text + image"]
    cmap = LinearSegmentedColormap.from_list("ink", ["#f5f8fa", "#b1d6de", "#104d76"])
    fig, axes = plt.subplots(1, 2, figsize=(6.45, 2.72))
    for ax, key, title in zip(axes, ["text", "fusion"], titles):
        cm = np.array(report["scores"][key]["confusion"])
        freq = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(freq, cmap=cmap, vmin=0, vmax=1, aspect="auto")
        for (i, j), count in np.ndenumerate(cm):
            ax.text(j, i, str(count), ha="center", va="center", fontsize=12,
                    color="white" if freq[i, j] > .69 else "#112c43",
                    fontweight="bold" if i == j else "normal")
        ax.set(xticks=range(3), xticklabels=labels, yticks=range(3), yticklabels=labels)
        ax.set_title(title, fontsize=11, pad=5, fontweight="bold")
        ax.set_xlabel("预测类别" if chinese else "Prediction", labelpad=2)
        ax.set_xticks([.5, 1.5], minor=True)
        ax.set_yticks([.5, 1.5], minor=True)
        ax.grid(which="minor", color="white", linewidth=1.7)
        ax.tick_params(which="both", length=0)
        ax.spines[:].set_visible(False)
    axes[0].set_ylabel("真实类别" if chinese else "Truth", labelpad=4)
    fig.subplots_adjust(left=.122, right=.98, top=.855, bottom=.22, wspace=.30)
    fig.savefig(out / "confusion.png", dpi=300)
    plt.close(fig)


def sweep(report, out):
    setting = report["tuning"]["settings"]["joint"]
    with (out / "search.csv").open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if float(r["gamma"]) == setting["gamma"]]
    x = [float(r["w"]) for r in rows]
    fig, ax = plt.subplots(figsize=(6.45, 2.43))
    ax.axvline(setting["w"], color="#74818c", linestyle="--", linewidth=1)
    for key, label, color, marker in [
            ("accuracy", "准确率" if chinese else "Accuracy", blue, "o"),
            ("macro_f1", "宏平均 F1" if chinese else "Macro-F1", warm, "s")]:
        y = [float(r[key])*100 for r in rows]
        ax.plot(x, y, color=color, marker=marker, markersize=4, lw=1.65, label=label)
        y0 = y[x.index(setting["w"])]
        ax.annotate(f"{y0:.2f}", (setting["w"], y0),
                    xytext=(0, 7 if key == "accuracy" else -15),
                    ha="center", textcoords="offset points", color=color, fontsize=9,
                    bbox=dict(facecolor="white", edgecolor="none", pad=.4))
    ax.set_ylabel("得分（%）" if chinese else "Score (%)")
    ax.set_xlabel("图像权重 w" if chinese else "Image weight w", labelpad=2)
    ax.set_xticks(x)
    ax.margins(x=.035, y=.25)
    ax.grid(axis="y", color="#dfe5ea", lw=.6)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, .976), ncol=2,
              frameon=False, fontsize=9, borderaxespad=0)
    fig.subplots_adjust(left=.116, right=.97, top=.82, bottom=.24)
    fig.savefig(out / "weights.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=Path("results"))
    out = p.parse_args().output
    report = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    confusion(report, out)
    sweep(report, out)
