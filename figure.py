"""Render the matched comparison and all eleven paired effects."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze import analysis, read


def plot(items, summary, out):
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.3), gridspec_kw={"width_ratios": [1, 1.28]})
    fig.subplots_adjust(top=.70, bottom=.19, left=.075, right=.97, wspace=.27)
    ink = "#173148"
    colors = ["#046e68", "#c04424"]
    fig.text(.033, .89, "Which view did the model need?", color=ink, weight="bold", fontsize=21)
    fig.text(.034, .815, "CityCube   /   11 matched questions   /   13 required and 38 distractor views, removed one at a time",
             color="#466073", fontsize=11)
    left.set_title("A    Original answer hit rate", loc="left", fontsize=12, color=ink, pad=12, weight="bold")
    right.set_title("B    Hit-rate gap per question (pp)", loc="left", fontsize=12, color=ink, pad=12, weight="bold")
    for ax in (left, right):
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6, colors="#42596a")
        ax.set_facecolor("#f5f8fa")
    left.grid(axis="x", color="#dfe7eb")
    right.grid(axis="y", color="#dfe7eb")
    right.axhline(0, lw=1, color=ink)
    left.set_xlim(0, 101)
    left.set_ylim(-.6, 2.6)
    left.set_yticks([2, 1, 0], ["None", "Distractor", "Required"])
    left.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    right.set_ylim(-110, 110)
    right.set_yticks([-100, -50, 0, 50, 100])
    for i, model in enumerate(("2B", "8B")):
        means = {r["contrast"]: r for r in summary if r["benchmark"] == "All" and r["model"] == model}
        vals = np.array([means["loo_required"]["before"], means["loo_distractor"]["after"],
                         means["loo_required"]["after"]]) * 100
        y = np.array([2, 1, 0]) + (.18 if not i else -.18)
        left.barh(y, vals, color=colors[i], height=.28, label=f"Qwen3-VL {model}")
        for pos, v in zip(y, vals):
            left.text(v + 2, pos, f"{v:.1f}%", color=ink, va="center", fontsize=10)
        points = [r for r in items if r["model"] == model and r["contrast"] == "role_gap"]
        x = np.arange(len(points))
        right.bar(x + (i-.5)*.36, [100*r["drop"] for r in points], width=.33, color=colors[i])
        right.set_xticks(x, [r["item"][1:] for r in points])
    fig.legend(*left.get_legend_handles_labels(), loc="upper right", bbox_to_anchor=(.985,.99),
               ncol=2, frameon=False, fontsize=10)
    fig.text(.033, .048, "Gap = hit rate after removing a distractor minus hit rate after removing a required view. "
             "Zero means a tie.", fontsize=10, color=ink)
    fig.savefig(out / "views.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/outcomes.csv"))
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    plot(*analysis(read(args.data), args.out), args.out)
