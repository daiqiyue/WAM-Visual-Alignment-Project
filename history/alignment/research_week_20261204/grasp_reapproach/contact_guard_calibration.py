"""Calibrate selective contact decisions from original clean training scores."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np

from ..camera_geometry_gate.qualify import read, sha, write
from ..heldout_reporting import grasp_alignment_readout as model
from . import alarm_physics, contact_transfer


HERE = contact_transfer.HERE
CALIBRATION = HERE / "contact_guard_thresholds.json"
REPORT = HERE / "contact_guard_calibration_verified.json"
DEVELOPMENT = HERE / "contact_transfer_verified.json"
TRAIN_FALSE_FRACTION = .05
GATE = dict(max_validation_held_episodes=3, max_development_held_cases=4,
            min_development_unheld=5, min_prior_failed_unheld=3)


def freeze():
    fit = read(contact_transfer.CLEAN_PROOF)
    assert fit["heads_sha"] == sha(contact_transfer.CLEAN_HEADS) and fit["plus_training_inputs"] == 0
    heads = read(contact_transfer.CLEAN_HEADS)
    proofs = fit["input_proofs"]
    folder = model.feature_root()
    minima = {arm: {} for arm in model.ARMS}
    train_ids, kept_rows = set(), 0
    for task in range(10):
        table = folder / f"task_{task}.npz"
        rows = table.with_suffix(".json")
        assert sha(table) == proofs[str(table)] and sha(rows) == proofs[str(rows)]
        records = read(rows)["rows"]
        with np.load(table, allow_pickle=False) as data:
            for i, row in enumerate(records):
                if row["split"] != "train":
                    continue
                episode = row["episode"]
                train_ids.add(episode)
                kept_rows += 1
                if row["class_name"] != "held":
                    continue
                causal, rgb = data["proprio"][i], data["visual"][i]
                aligned = np.r_[rgb[:224], causal[136:143], rgb[224:], causal[143:150]]
                prediction = contact_transfer.predict(task, row["target"], causal[:136], aligned, heads)
                for arm, score in prediction.items():
                    minima[arm][episode] = min(minima[arm].get(episode, 1.0), score)
    assert kept_rows == fit["train_rows"] == 700
    thresholds = {}
    for arm, values in minima.items():
        ordered = sorted(values.values())
        assert len(ordered) >= 200
        thresholds[arm] = min(.5, ordered[int(TRAIN_FALSE_FRACTION * len(ordered))])
        assert sum(score < thresholds[arm] for score in ordered) <= int(TRAIN_FALSE_FRACTION * len(ordered))
    files = [Path(__file__), HERE / "contact_guard_calibration.md", contact_transfer.CLEAN_HEADS,
             contact_transfer.CLEAN_PROOF, Path(contact_transfer.__file__), Path(model.__file__)]
    write(CALIBRATION, dict(sources={**proofs, **{str(p): sha(p) for p in files}}, thresholds=thresholds,
                            train_episodes=len(train_ids), train_rows=kept_rows,
                            training_held_episodes=len(minima[model.ARMS[0]]),
                            maximum_first_alert_rate=TRAIN_FALSE_FRACTION, criterion=GATE,
                            plus_training_inputs=0, development_probabilities_used=0, optimizer_updates=0))
    print("Clean-only thresholds", thresholds, flush=True)


def score():
    lock = read(CALIBRATION)
    assert lock["plus_training_inputs"] == lock["development_probabilities_used"] == 0
    assert all(sha(Path(p)) == digest for p, digest in lock["sources"].items())
    dev = read(DEVELOPMENT)
    assert dev["lock"] == sha(contact_transfer.LOCK) and dev["model_updates"] == dev["plus_training_inputs"] == 0
    # The alarm receipts store the verified reference outcome separately from the physical label.
    ground = read(alarm_physics.HERE / "alarm_physics_verified.json")["rows"]
    parent = {row["case"]: row["guarded_outcome"] for row in ground}
    fit = read(contact_transfer.CLEAN_PROOF)
    held_validation = [row for row in fit["validation_predictions"] if row["class_name"] == "held"]
    results = {}
    for arm, threshold in lock["thresholds"].items():
        validation_alerts = {row["episode"] for row in held_validation if row["held_probability"][arm] < threshold}
        cases = [row for row in dev["rows"] if row["probabilities"][arm] < threshold]
        alarms = Counter(row["class_name"] for row in cases)
        prior_failed = sum(row["class_name"] == "unheld" and not parent[row["case"]] for row in cases)
        passes = (len(validation_alerts) <= GATE["max_validation_held_episodes"]
                  and alarms["held"] <= GATE["max_development_held_cases"]
                  and alarms["unheld"] >= GATE["min_development_unheld"]
                  and prior_failed >= GATE["min_prior_failed_unheld"])
        results[arm] = dict(threshold=threshold, validation_held_alerts=len(validation_alerts),
                            validation_held_episodes=len({row["episode"] for row in held_validation}),
                            dev_alerts=dict(alarms), dev_old_failure_and_unheld=prior_failed,
                            selected_cases=[row["case"] for row in cases], qualifies=passes)
    write(REPORT, dict(calibration=sha(CALIBRATION), development=sha(DEVELOPMENT),
                       original_clean_training_only=True, plus_training_inputs=0, new_policy_rollouts=0,
                       metrics=results))
    print("Selective guard admission", results, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "score"))
    args = parser.parse_args()
    {"freeze": freeze, "score": score}[args.mode]()
