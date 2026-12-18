"""Plot the paired cup-release counts and opening errors from verified rows."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent


def draw(results):
    colors = ("#285678", "#AC5531")
    fig, (outcome, geometry) = plt.subplots(
        1, 2, figsize=(11, 4.1), layout="constrained", gridspec_kw={"width_ratios": [1.2, 1]}
    )
    groups = ("original_tape", "matched_pause", "horizontal_center", "xyz_lower")
    labels = ("Whole-task success", "Stable placement after release")
    metrics = ("success", "detached_on_17_through_24")
    positions = np.arange(len(groups))
    for index, (metric, label, color) in enumerate(zip(metrics, labels, colors)):
        counts = [results["summaries"][group][metric].get("True", 0) for group in groups]
        centers = positions + (index - .5) * .28
        outcome.bar(centers, counts, width=.27, color=color, label=label)
        for center, count in zip(centers, counts):
            outcome.text(center, count + .095, str(count), ha="center",
                         color=color, fontsize=10, fontweight="bold")
    outcome.set(
        ylim=(0, 5.1), yticks=range(6), xticks=positions,
        xticklabels=["Original", "Matched pause", "XY", "XY + height"],
        ylabel="Successful cases out of 5", title="Paired outcomes across three physical starts"
    )
    outcome.yaxis.grid(alpha=.18)
    outcome.set_axisbelow(True)
    outcome.legend(loc="upper left", frameon=False, fontsize=9)
    geometry.plot([0, 12], [0, 12], color="#A4ACB5", lw=1, ls="--", zorder=1)
    xy = [row["horizontal_center.release_xy_cm"] for row in results["replay_rows"]]
    xyz = [row["xyz_lower.release_xy_cm"] for row in results["replay_rows"]]
    geometry.scatter(xy, xyz, s=54, c="#596874", edgecolors="white", linewidth=.6, zorder=3)
    biggest_change = max(range(len(xy)), key=lambda index: xyz[index] - xy[index])
    largest_error = int(np.argmax(xy))
    for label, index, position in [
        ("Horizontal error increased", biggest_change, (.4, 6.25)),
        ("No downward command", largest_error, (4.6, 10.85)),
    ]:
        geometry.annotate(label, xy=(xy[index], xyz[index]), xytext=position, fontsize=9,
                          arrowprops={"arrowstyle": "-", "color": "#6B7683"}, color="#34404D")
    geometry.set(
        xlabel="XY-only error at opening (cm)", ylabel="XY + height error at opening (cm)",
        xlim=(0, 12), ylim=(0, 12), xticks=[0, 3, 6, 9, 12], yticks=[0, 3, 6, 9, 12],
        title="Horizontal placement error"
    )
    for axis in (outcome, geometry):
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["left", "bottom"]].set_color("#B1BAC5")
    fig.savefig(ROOT / "cup_release_replay.pdf")
    fig.savefig(ROOT / "cup_release_replay.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    draw(json.loads((ROOT / "verified.json").read_bytes()))
