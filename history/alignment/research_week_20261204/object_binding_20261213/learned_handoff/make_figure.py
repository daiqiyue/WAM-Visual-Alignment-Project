"""Plot the verified continuation results and calibration on recorded prefixes."""
from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


POSE = "#758393"
VISUAL = "#007a6d"
ARCHIVE = "#29394d"


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = json.loads(args.report.read_text())
    assert result["cases"] == len(result["case_results"]) == 56 and not result["partial"]
    assert result["continuation"]["ood"]["n"] == 48 and result["continuation"]["clean"]["n"] == 8
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelcolor": "#263547",
        "text.color": "#263547",
        "axes.titleweight": "bold",
    })
    figure, (calibration, control) = plt.subplots(1, 2, figsize=(8.1, 3.05), layout="constrained")
    order = ("clean", "ood")
    titles = ("Clean", "OOD")
    x = np.arange(len(order))
    for arm, name, color, offset in (
        ("pose", "Proprioceptive gate", POSE, -.17),
        ("visual", "Visual gate", VISUAL, .17),
    ):
        loss = [result["detector"][key]["original"]["arms"][arm]["case_weighted_brier"] for key in order]
        calibration.bar(x + offset, loss, width=.28, color=color, label=name)
        for i, value in enumerate(loss):
            calibration.annotate(f"{value:.3f}", (i + offset, value), xytext=(0, 3),
                                 textcoords="offset points", ha="center", fontsize=8)
    calibration.set_xticks(x, titles)
    calibration.set_ylim(0, calibration.get_ylim()[1] * 1.14)
    calibration.set_title("A   Detachment on the original tape", loc="left")
    calibration.set_ylabel("Case-weighted Brier score")
    calibration.spines["left"].set_visible(False)
    calibration.grid(axis="y", alpha=.25)
    calibration.set_axisbelow(True)
    calibration.legend(fontsize=8, frameon=False)

    for arm, name, color, offset in (
        ("archive", "Archived", ARCHIVE, -.23),
        ("pose", "Proprioceptive", POSE, 0),
        ("visual", "Visual", VISUAL, .23),
    ):
        groups = [result["continuation"][key] for key in order]
        rates = [100 * row[arm] / row["n"] for row in groups]
        control.bar(x + offset, rates, width=.20, label=name, color=color)
        for i, (value, row) in enumerate(zip(rates, groups, strict=True)):
            control.annotate(f'{row[arm]}/{row["n"]}', (i + offset, value), xytext=(0, 3),
                             textcoords="offset points", ha="center", fontsize=8)
    control.set_xticks(x, titles)
    control.set_ylim(0, 121)
    control.set_yticks([0, 25, 50, 75, 100])
    control.set_title("B   Completion after the gate", loc="left")
    control.set_ylabel("Whole-task success (%)")
    control.spines["left"].set_visible(False)
    control.grid(axis="y", alpha=.25)
    control.set_axisbelow(True)
    control.legend(fontsize=8, frameon=False, loc="upper left", ncols=3)
    figure.savefig(args.output.with_suffix(".pdf"))
    figure.savefig(args.output.with_suffix(".png"), dpi=220)
    plt.close(figure)


if __name__ == "__main__":
    main()
