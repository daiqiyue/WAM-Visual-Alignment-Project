"""Re-enter a terminal partial shard without re-running validated outcomes."""

from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ..camera_geometry_gate.qualify import read,sha
from . import evaluate


def remaining(plan,slot):
    pending=[]
    for cid in plan["groups"][slot]:
        candidates=list(evaluate.RUNS.glob(f"GPU_*/{cid}/verified.json"))
        if not candidates:
            pending.append(cid)
            continue
        path,=candidates
        r=read(path)
        assert r["lock"]==sha(evaluate.LOCK) and r["checkpoint"]==plan["checkpoint"]
        assert r["reference"]==plan["cases"][cid]["reference"]
        ref=read(Path(r["reference"]))
        assert r["first"]==ref["first"] and r["success"] in (True,False)
        assert all(sha(path.with_name(k))==h for k,h in r["assets"].items())
        a=np.load(path.with_name("actions.npy"),allow_pickle=False)
        b=np.load(Path(r["reference"]).with_name("actions.npy"),allow_pickle=False)
        n=r["identical_prefix"]
        assert n<=min(len(a),len(b))
        np.testing.assert_array_equal(a[:n],b[:n])
    return pending


def run(slot):
    plan=evaluate.locked()
    pending=remaining(plan,slot)
    if not pending:
        return
    groups=list(plan["groups"])
    groups[slot]=pending
    plan=dict(plan,groups=groups)
    print("Terminal partial shard",slot,"to finish",pending,flush=True)
    with patch.object(evaluate,"locked",lambda:plan):
        evaluate.run(slot)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("slot",type=int)
    run(p.parse_args().slot)
