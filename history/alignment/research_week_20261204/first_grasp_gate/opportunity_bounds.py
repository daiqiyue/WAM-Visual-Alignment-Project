"""Count the maximum coverage of the frozen first-grasp intervention."""

import csv
from fractions import Fraction
from math import ceil

from ..camera_geometry_gate.qualify import read, sha, write
from ..layout_support_diagnostic.broad_failure_stages import RECEIPTS
from .shadow import HERE, PLAN


def summarize(rows, target_rate):
    original = sum(r["original"] for r in rows)
    changed = [r for r in rows if r["switch"] is not None]
    possible_gains = [r for r in changed if not r["original"]]
    possible_losses = len(changed) - len(possible_gains)
    best_count = original + len(possible_gains)
    target_count = ceil(target_rate * len(rows))
    return dict(n=len(rows), original=original, switches=len(changed),
                potential_gains=len(possible_gains), potential_losses=possible_losses,
                native_succeeded_from_start=sum(r["native"] for r in possible_gains),
                frozen_min=original - possible_losses, frozen_max=best_count,
                impossible_even_if_all_switches_succeed=max(0, target_count - best_count),
                target_count=target_count)


def main():
    shadow_path = HERE / "shadow_verified.json"
    panel_dir = HERE.parent / "heldout_reporting" / "broad_closed_loop_results"
    csv_path = panel_dir / "paired.csv"
    score_path = panel_dir / "verified.json"
    shadow, scores, receipts = (read(p) for p in (shadow_path, score_path, RECEIPTS))
    assert shadow["lock"] == sha(PLAN)
    assert all(sha(HERE / p) == h for p, h in shadow["sources"].items())
    assert scores["csv_sha256"] == sha(csv_path) and scores["lock"] == receipts["lock"]
    assert shadow["new_policy_rollouts"] == shadow["plus_training_inputs"] == 0
    with csv_path.open(newline="") as stream:
        original = {r["case"]: r for r in csv.DictReader(stream)}
    assert len(original) == len(shadow["rows"]) == scores["paired_cases"] == 320
    assert {r["case"] for r in shadow["rows"]} == original.keys()

    rows = []
    for r in shadow["rows"]:
        previous = original[r["case"]]
        assert r["category"] == previous["category"] and r["receipt"] == previous["router_receipt"]
        assert r["actor"] == previous["actor"] and int(r["original"]) == int(previous["router"])
        rows.append(dict(case=r["case"], category=r["category"], switch=r["switch"],
                         original=r["original"], native=bool(int(previous["native"]))))

    clean = [r for r in rows if r["category"] == "Clean"]
    assert len(clean) == 40 and all(r["switch"] is None for r in clean)
    clean_successes = sum(r["original"] for r in clean)
    target = Fraction(clean_successes, len(clean)) - Fraction(1, 10)
    ood = [r for r in rows if r["category"] != "Clean"]
    visual = [r for r in ood if r["category"] != "Language Instructions"]
    categories = sorted({r["category"] for r in ood})
    write(HERE / "opportunity_bounds.json", dict(
        sources={str(p):sha(p) for p in (PLAN, shadow_path, score_path, csv_path, RECEIPTS)},
        clean_successes=clean_successes, clean_cases=len(clean), target_ood_rate=float(target),
        ood_all=summarize(ood, target), ood_visual_physical=summarize(visual, target),
        categories={g:summarize([r for r in ood if r["category"] == g], target) for g in categories},
        scope="Frozen shadow coverage bound. Full native from the start differs from switching later.",
        rows=rows, new_policy_rollouts=0, plus_training_inputs=0))


if __name__ == "__main__":
    main()
