"""Publish the eligible clean training and held-out masks after real label replay."""

from collections import Counter
from unittest.mock import patch

import numpy as np

from v33.common import ROOT, digest, now, sha, write
from v166_clean_object_motion_readout.probe import read

from . import static_context_population as population
from . import static_context_screen as screen
from .static_work_surface_screen import work_surface_masks


def run():
    with patch.multiple(screen, BASE=population.BASE, PLAN=population.PLAN, matched_masks=work_surface_masks):
        plan, records, coverage, receipts, rejected = screen.label_readback()
    split_path = ROOT / "dataset_split_v3.json"
    original = {x["episode_index"]: (x["split"], x["task_index"]) for x in read(split_path)["episodes"]}
    groups = {"train": [], "validation": []}
    for key, (row, (surface, control)) in sorted(records.items()):
        assert key == (row["episode"], row["frame"], row["view"])
        assert original[row["episode"]] == (row["split"], row["task"])
        assert surface.sum() == control.sum() and (surface & control).sum() == 0
        assert not surface.reshape(2, 14, 2, 14)[1].any()
        groups[row["split"]].append(dict(row, work_surface=np.flatnonzero(surface).tolist(),
                                         equal_size_control=np.flatnonzero(control).tolist()))
    assert not ({r["episode"] for r in groups["train"]} & {r["episode"] for r in groups["validation"]})
    stats = {split: dict(views=len(rows), episodes=len({r["episode"] for r in rows}),
                         windows=len({(r["episode"], r["frame"]) for r in rows}),
                         tasks=dict(sorted(Counter(str(r["task"]) for r in rows).items())))
             for split, rows in groups.items()}
    report = dict(utc=now(), plan=plan["identity_sha256"], original_clean_only=True,
                  population=stats, minimum_work_fraction=screen.PURE, eligible_masks=groups,
                  rejected_labels=rejected, label_coverage=coverage,
                  source_sha256={**receipts, str(split_path): sha(split_path)}, new_policy_updates=0, shared_writes=0)
    report["identity_sha256"] = digest(report)
    output = population.BASE / "support_manifest.json"
    assert not output.exists()
    write(output, report)
    print(output, stats, flush=True)


if __name__ == "__main__":
    run()
