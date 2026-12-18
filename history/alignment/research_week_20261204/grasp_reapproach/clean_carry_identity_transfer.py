"""Evaluate an eligible clean carried-object identity head on the locked alarm panel."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ..camera_geometry_gate.qualify import read, sha, write
from . import clean_carry_identity as trained
from . import contact_transfer as replay


HERE = trained.HERE
OUT = trained.OUT / "transfer"
LOCK = OUT / "lock.json"
FIT = trained.OUT / "verified.json"
HEADS = trained.OUT / "heads.json"
BASELINE = HERE / "contact_transfer_verified.json"
DECISION = trained.OUT / "transfer_decision.json"


def freeze():
    fit = read(FIT)
    assert fit["lock"] == sha(trained.LOCK) and fit["heads"] == sha(HEADS)
    assert fit["plus_training_inputs"] == fit["new_policy_rollouts"] == 0
    assert all(sha(Path(p)) == h for p, h in fit["sources"].items())
    eligible = fit["clean_transfer_eligible"]
    write(DECISION, dict(clean_fit=sha(FIT), eligible=eligible, plus_training_inputs=0))
    if not eligible:
        print("Clean validation did not admit visual identity transfer", flush=True)
        return
    base = replay.checked()
    fixed = read(BASELINE)
    assert fixed["lock"] == sha(replay.LOCK) and len(fixed["rows"]) == 59
    assert set(base["cases"]) == {row["case"] for row in fixed["rows"]}
    classes = set(read(HEADS)["classes"])
    assert all(trained.identity(row["role"]) in classes for row in base["cases"].values())
    files = (Path(__file__), HERE / "CLEAN_IDENTITY_TRANSFER.sbatch", HERE / "CLEAN_IDENTITY_DISPATCH.sbatch",
             DECISION, trained.LOCK, FIT, HEADS, replay.LOCK, BASELINE, Path(replay.__file__),
             HERE / "contact_guard_calibration_verified.json")
    OUT.mkdir()
    write(LOCK, dict(base, sources={**base["sources"], **{str(p): sha(p) for p in files}},
                     identity_heads=sha(HEADS), shortlist_thresholds_from_clean=True))
    print("Frozen identity transfer on 59 matching instants", sha(LOCK), flush=True)


def scoped(encode=None):
    context = ExitStack()
    context.enter_context(patch.object(replay, "HERE", OUT))
    context.enter_context(patch.object(replay, "LOCK", LOCK))
    if encode is not None:
        context.enter_context(patch.object(replay, "predict", encode))
    return context


def run(slot):
    heads = read(HEADS)
    assert sha(HEADS) == read(LOCK)["identity_heads"]

    def encode(task, role, causal, visual, _):
        name = trained.identity(role)
        expected = heads["classes"][name]
        common = np.r_[causal, visual[224:231], visual[455:462]]
        aligned = np.r_[common, visual[:224], visual[231:455]]
        return {arm: float(trained.predict(head, common if arm == trained.ARMS[0] else aligned)[0, expected])
                for arm, head in heads["models"].items()}

    with scoped(encode):
        replay.run(slot)


def report():
    with scoped():
        lock = replay.checked()
        rows = {case: replay.current_receipt(case) for case in lock["cases"]}
    baseline = {row["case"]: row for row in read(BASELINE)["rows"]}
    assert len(rows) == 59 and all(rows.values()) and set(rows) == set(baseline)
    for case, row in rows.items():
        for field in ("tick", "category", "role", "camera_sha256", "class_name", "past_exact_actions", "contact_last_eight"):
            assert row[field] == baseline[case][field], (case, field)
    physics = {row["case"]: row for row in read(HERE / "alarm_physics_verified.json")["rows"]}
    evidence = read(HEADS)
    metrics = {}
    for arm in trained.ARMS:
        selected = [row for row in rows.values()
                    if row["probabilities"][arm] < evidence["thresholds"][arm][trained.identity(row["role"])]]
        alarms = Counter(r["class_name"] for r in selected)
        previously_failed_unheld = sum(r["class_name"] == "unheld" and not physics[r["case"]]["guarded_outcome"]
                                      for r in selected)
        metrics[arm] = dict(alarms=dict(alarms), previously_failed_unheld=previously_failed_unheld,
                            selected_cases=[r["case"] for r in selected],
                            qualifies_development_readout=(alarms["held"] <= 4 and alarms["unheld"] >= 5
                                                           and previously_failed_unheld >= 3))
    write(OUT / "verified.json", dict(lock=sha(LOCK), rows=list(rows.values()), metrics=metrics,
                                      plus_training_inputs=0, new_policy_rollouts=0))
    print("Clean-trained identity verification at matched alarms", metrics, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "run", "report"))
    parser.add_argument("slot", nargs="?", type=int)
    args = parser.parse_args()
    if args.mode == "run":
        run(args.slot)
    else:
        {"freeze": freeze, "report": report}[args.mode]()
