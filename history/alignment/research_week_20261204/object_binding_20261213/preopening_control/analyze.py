"""Summarize verified control results with physical-start-paired comparisons."""

from argparse import ArgumentParser
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from packet import ARMS


def compare(rows, new, control, metric):
    eligible = [r for r in rows if all(r["outcomes"][a][metric] is not None for a in (new, control))]
    diff = [int(r["outcomes"][new][metric]) - int(r["outcomes"][control][metric]) for r in eligible]
    grouped = defaultdict(lambda: defaultdict(list))
    for r, value in zip(eligible, diff, strict=True):
        grouped[r["task"]][r["physical_start"]].append(value)
    generator = np.random.default_rng(20261214)
    totals = np.zeros((5000, 2), dtype=np.float64)
    for task in grouped.values():
        strata = np.array([(sum(values), len(values)) for values in task.values()])
        picked = generator.integers(len(strata), size=(len(totals), len(strata)))
        totals += strata[picked].sum(axis=1)
    bounds = np.quantile(100 * totals[:, 0] / totals[:, 1], [.025, .975]).tolist() if eligible else None
    return dict(cases=len(eligible), gains=[r["case"] for r, change in zip(eligible, diff) if change > 0],
                losses=[r["case"] for r, change in zip(eligible, diff) if change < 0],
                difference_pp=100 * float(np.mean(diff)) if eligible else None, physical_start_interval_pp=bounds)


def run(receipt, output):
    data = json.loads(receipt.read_bytes())
    assert data["scope"] in ("pilot", "full") and data["protected_cases_read"] == 0
    rows = data["rows"]
    assert len(rows) == len({r["case"] for r in rows}) == (4 if data["scope"] == "pilot" else 56)
    scopes = dict(all=rows, clean=[r for r in rows if r["category"] == "Clean"],
                  ood=[r for r in rows if r["category"] != "Clean"])
    report = {}
    for name, value in scopes.items():
        report[name] = {
            f"{a}_vs_{b}": {metric: compare(value, a, b, metric)
                            for metric in ("success", "stable_mug_after_opening", "terminal_detached_first")}
            for a, b in (("coordinate", "native"), ("margin", "native"), ("margin", "coordinate"))
        }
    flat = []
    for row in rows:
        event = row["event"]
        flattened = dict(case=row["case"], task=row["task"], category=row["category"], physical_start=row["physical_start"],
                         first_action_difference=row["first_action_difference"],
                         planned_opening_lead=None if event is None else event["offset"])
        for arm in ARMS:
            flattened.update({f"{arm}_{k}": v for k, v in row["outcomes"][arm].items()})
            geom = row["measured_geometry"].get(arm, {})
            flattened.update({f"{arm}_{k}": geom.get(k) for k in
                              ("packet_excess_cm", "opening_excess_cm", "contact_bits_at_opening")})
        flat.append(flattened)
    with output.with_suffix(".csv").open("x", newline="") as stream:
        table = csv.DictWriter(stream, list(flat[0]))
        table.writeheader()
        table.writerows(flat)
    with output.with_suffix(".json").open("x") as stream:
        json.dump(dict(scope=data["scope"], summaries=data["summary"], contrasts=report,
                       protected_cases_read=0), stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("verified", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.verified, args.output)
