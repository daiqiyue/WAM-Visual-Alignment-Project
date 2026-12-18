"""Localize failure stages in the already executed privileged fragments."""

from pathlib import Path
from tempfile import TemporaryDirectory
import sys
from unittest.mock import patch

import numpy as np

from ..camera_geometry_gate.qualify import read, sha, write
from ..clean_appearance_router import official_failure_replay as replay
from .oracle import HERE, LOCK


def first_true(mask, start, stop):
    indices = np.flatnonzero(mask[start:stop])
    return int(start+indices[0]) if len(indices) else None


def readback(trace, result):
    samples = trace.samples
    goal_values = np.asarray([item[-1] for item in samples], dtype=bool)
    closed = np.asarray([bool(item[0]) for item in samples])
    contact = np.asarray([item[1] for item in samples])
    tracked = np.asarray([item[2] for item in samples])
    handoff = result["handoff"]
    lost = [{"goal": g, "first_loss": first_true(~goal_values[:, i], handoff+1, len(samples))}
            for i, g in enumerate(trace.goals) if goal_values[handoff, i] and not goal_values[-1, i]]
    events = []
    for item in result["attempts"]:
        name = trace.subject_bodies[item["goal"][1]]
        index = trace.names.index(name)
        start, end = item["trial_window"]
        assert end < len(samples) and handoff <= start < end
        sustained = (contact[:, index] == 3) & closed
        confirmed = sustained[:-2] & sustained[1:-1] & sustained[2:]
        distances = np.linalg.norm(tracked[:, index] - tracked[start, index], axis=-1)
        events.append(dict(goal=item["goal"], first_close=first_true(closed, start+1, end+1),
                           first_stable_grasp=first_true(confirmed, start+1, end-1),
                           first_two_cm_motion=first_true(distances > .02, start+1, end+1)))
    return dict(attempts=events, lost=lost)


def run(source, out):
    import torch
    from expanded_plus.protocol import CONFIG, VENDOR
    from simulator_logging import prepare_simulator_logging
    import os

    data, lock = read(source), read(LOCK)
    assert data["lock"] == sha(LOCK) and data["new_policy_scores"] == 0
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and os.environ["MUJOCO_GL"] == "disable"
    assert all(sha(Path(name)) == h for name, h in data["sources"].items())
    out.mkdir()
    prepare_simulator_logging(out)
    torch.set_num_threads(1)
    sys.path.insert(0, str(VENDOR))
    os.environ["LIBERO_CONFIG_PATH"] = str(CONFIG)
    from libero.libero.envs import env_wrapper

    rows = []
    for path in sorted(data["sources"]):
        original = Path(path)
        result = read(original)
        item = lock["cases"][result["case"]]
        old = read(Path(item["paths"]["receipt"]))
        suffix = original.with_name("suffix.npy")
        assert sha(suffix) == result["suffix"]
        actual = np.vstack((np.load(item["paths"]["actions"], allow_pickle=False)[:item["prefix"]],
                            np.load(suffix, allow_pickle=False)))
        with TemporaryDirectory() as temporary:
            place = Path(temporary)
            np.save(place/"actions.npy", actual, allow_pickle=False)
            write(place/"reference.json", dict(old, steps=len(actual), success=result["success"]))
            assets = dict(receipt=str(place/"reference.json"), actions=str(place/"actions.npy"),
                          initial=item["paths"]["initial"])
            with patch.object(replay, "progress", lambda trace: readback(trace, result)):
                telemetry = replay.replay(item["case"], assets, env_wrapper.ControlEnv)
        rows.append(dict(case=result["case"], **telemetry))
        print("Verified archived fragment contacts", result["case"], flush=True)
    assert len(rows) == 8
    attempts = [a for row in rows for a in row["attempts"]]
    counts = dict(attempts=len(attempts), stable_target_grasp=sum(a["first_stable_grasp"] is not None for a in attempts),
                  target_moved_two_cm=sum(a["first_two_cm_motion"] is not None for a in attempts),
                  lost_before_first_close=sum(bool(row["attempts"]) and bool(row["lost"]) and
                      (row["attempts"][0]["first_close"] is None or
                       min(g["first_loss"] for g in row["lost"]) < row["attempts"][0]["first_close"]) for row in rows))
    write(out/"verified.json", dict(source=str(source), sha256=sha(source), rows=rows, counts=counts,
                                  plus_training_inputs=0, new_policy_scores=0))
    print(counts, flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
