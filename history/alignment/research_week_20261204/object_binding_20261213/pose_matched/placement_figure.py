"""Plot the pre-opening clean supervision comparisons after checkpoint recovery."""
from argparse import ArgumentParser
import json
from hashlib import sha256
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def verified(folder):
    result = (folder / "verified.json").read_bytes()
    receipt = json.loads((folder / "independent.json").read_bytes())
    assert receipt["parent"] == sha256(result).hexdigest()
    return json.loads(result)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("fit", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--scaled", type=Path)
    p.add_argument("--strong", type=Path)
    args = p.parse_args()
    result = verified(args.fit)
    keys = ("relative_location", "window_coords", "region_margin")
    marks = [result["geometry"][key]["all"] for key in keys]
    labels = ["Original relative", "Extra coordinates", "Receiver margin"]
    colors = ["#79879a", "#405a79", "#087966"]
    if args.scaled:
        marks.append(verified(args.scaled)["comparison"]["all"])
        labels.append("Lower-gradient margin")
        colors.append("#a25a31")
    if args.strong:
        marks.append(verified(args.strong)["comparison"]["all"])
        labels.append("Higher-gradient coordinates")
        colors.append("#8b658e")
    assert all(r["windows"] == 160 and r["episodes"] == 53 for r in marks)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titleweight": "bold"})
    fig, (a, b) = plt.subplots(1, 2, figsize=(8, 2.95), layout="constrained")
    y = np.arange(len(labels))
    means = [r["brier"] for r in marks]
    a.barh(y, means, height=.58, color=colors, alpha=.86)
    for i, (v, metrics) in enumerate(zip(means, marks, strict=True)):
        a.scatter(metrics["per_seed_brier"], np.full(3, i), color="#1a3045", s=17, edgecolors="white",
                  linewidths=.65, zorder=3)
        a.text(max(v, max(metrics["per_seed_brier"])) + .005, i, f"{v:.3f}", va="center", fontsize=8)
    a.set(xlabel="Episode-weighted region Brier ↓",
          ylim=(len(labels)-.55, -.45), xlim=(0, max(max(r["per_seed_brier"]) for r in marks)+.048))
    a.set_yticks(y, labels)
    a.set_title("A   Probabilities near opening", loc="left")
    a.grid(axis="x", alpha=.25)
    a.set_axisbelow(True)
    a.spines["left"].set_visible(False)

    inside = [r["false_inside"] for r in marks]
    outside = [r["false_outside"] for r in marks]
    b.barh(y-.15, inside, height=.26, color="#a25a31", label="False inside")
    b.barh(y+.15, outside, height=.26, color="#405a79", label="False outside")
    for i, (x, v) in enumerate(zip(inside, outside, strict=True)):
        b.text(x+.7, i-.15, str(x), ha="left", va="center", fontsize=8)
        b.text(v+.7, i+.15, str(v), ha="left", va="center", fontsize=8)
    b.set(ylim=(len(labels)-.55, -.45), xlim=(0, max(outside+inside)+8), yticks=[],
          xlabel="Misclassified windows out of 160")
    b.set_title("B   Fixed threshold errors", loc="left")
    b.spines["left"].set_visible(False)
    b.legend(fontsize=8, frameon=False, loc="lower right")
    b.grid(axis="x", alpha=.25)
    b.set_axisbelow(True)
    fig.savefig(args.output.with_suffix(".pdf"))
    fig.savefig(args.output.with_suffix(".png"), dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    main()
