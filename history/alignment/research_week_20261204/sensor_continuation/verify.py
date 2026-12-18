"""Validate the planned rollout receipts, preserve matched outcomes, and report."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np

from ..camera_geometry_gate.qualify import read, sha, write
from ..registered_continuation import experiment as previous
from .approach import Approach
from .evaluate import HERE, LOCK, RUNS, locked


def fixture():
    pose = np.r_[np.zeros(6), .02, -.02]
    source = dict(cmd=np.zeros((20,7)), pose=np.tile(pose,(20,1)), points=np.zeros((2,3)))
    source["cmd"][:,6] = -1.
    controller = Approach(source,np.zeros((2,3)),480,pose)
    packet,stage = controller.packet(pose,480,lambda:None)
    assert stage == "approach" and packet.shape == (8,7) and (packet[:,6] == 1.).all()
    assert controller.packet(pose,496,lambda:None) == (None,"entry_timeout")
    controller = Approach(source,np.zeros((2,3)),440,pose)
    lifted = pose.copy()
    lifted[2] = .035
    assert controller.packet(lifted,448,lambda:None)[1] == "approach"
    packet,stage = controller.packet(pose,456,lambda:None)
    assert stage == "fragment" and controller.entry_step == 456 and (packet[:,6] == 1.).all()
    packet,stage = controller.packet(pose,472,lambda:np.full((8,7),.25))
    assert stage == "fragment_mixed" and (packet[:4,6] == 1.).all() and (packet[4:] == .25).all()
    assert controller.packet(pose,480,lambda:None) == (None,"fragment_complete")


def verify(mode, output=None):
    fixture()
    plan = locked()
    original_plan = read(previous.LOCK)
    original_identity = sha(previous.control.LOCK)
    assert original_plan["checkpoint"] == plan["checkpoint"]
    cases = plan["cases"]
    live = {case for group in plan["groups"] for case in group}
    roster = plan["groups"][0] if mode=="smoke" else sorted(cases)
    totals = Counter()
    reports = []
    for name in roster:
        entry = cases[name]
        path = Path(entry["reference"])
        assert sha(path) == original_plan["sources"][str(path)]
        baseline = read(path)
        assert baseline["case"] == name and baseline["execution"] == original_identity
        if name not in live:
            assert not entry["applied"]
            row = dict(case=name, success=baseline["success"], steps=baseline["steps"], packets=[],
                       identical_prefix=baseline["steps"], decision=None)
        else:
            proof, = RUNS.glob(f"GPU_*/{name}/verified.json")
            row = read(proof)
            assert row["lock"] == sha(LOCK) and row["checkpoint"] == plan["checkpoint"]
            assert row["first"] == baseline["first"] and row["reference"] == entry["reference"]
            assert all(sha(proof.with_name(k)) == h for k,h in row["assets"].items())
            actual = np.load(proof.with_name("actions.npy"), allow_pickle=False)
            reference_actions = np.load(path.with_name("actions.npy"),allow_pickle=False)
            p = row["identical_prefix"]
            np.testing.assert_array_equal(actual[:p],reference_actions[:p])
            if not row["packets"]:
                np.testing.assert_array_equal(actual,reference_actions)
                assert row["success"] == baseline["success"]
            else:
                assert row["packets"][0]["step"] == p == row["decision"]["step"]
            row["receipt"] = str(proof)
        group = entry["group"]
        totals[group,"cases"] += 1
        totals[group,"baseline"] += int(baseline["success"])
        totals[group,"candidate"] += int(row["success"])
        totals[group,"wins"] += int(row["success"] and not baseline["success"])
        totals[group,"losses"] += int(baseline["success"] and not row["success"])
        totals[group,"intervened"] += bool(row["packets"])
        reports.append(dict(row, baseline=baseline["success"], group=group, reused=name not in live))
    path = output or (HERE/f"{mode}_verified.json")
    groups = {group:{k:totals[group,k] for k in ("cases","baseline","candidate","wins","losses","intervened")}
              for group in sorted({r["group"] for r in reports})}
    write(path, dict(lock=sha(LOCK), scope="already exposed clean and official Long viewpoint development",
                     clean_only=True, plus_training_inputs=0, groups=groups, rows=reports))
    print(groups, flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("smoke","full"))
    verify(cli.parse_args().mode)
