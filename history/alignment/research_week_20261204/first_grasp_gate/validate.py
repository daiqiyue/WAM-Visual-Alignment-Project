"""Audit first-attempt fallback on the original 70 independent clean demonstrations."""

from argparse import ArgumentParser
from pathlib import Path

import h5py
import numpy as np

from ..camera_geometry_gate.qualify import ALIGN,read,sha,write
from ..layout_support_diagnostic.closure_timing import read_bank
from ..residual_goal_readout import extract,recover
from .fit import DETECTOR,FIT,HERE,POSES
from .monitor import decision


def task_run(task,out):
    fit=read(FIT)
    assert all(sha(Path(p))==h for p,h in fit["sources"].items())
    assert fit["plus_training_inputs"]==0
    original=extract.locked()["tasks"][str(task)]
    _,events,_=read_bank()
    poses={r["episode"]:r["observations"] for r in read(POSES/f"task_{task}.json") if r["split"]=="validation"}
    detector=read(DETECTOR)
    top=fit["horizons"][str(task)]
    floor=fit["floors"].get(str(task))
    recover.WIDTH=512*1024
    result=[]
    cohort=[r for r in original["records"] if r["split"]=="validation"]
    with recover.RecoverableRange(original["url"],byte_limit=512*1024**2) as stream,h5py.File(stream,"r") as data:
        for r in cohort:
            e=r["episode"]
            label=events[task][e]
            assert label["split"]=="validation" and label["raw_demo"]==r["raw_demo"]
            raw=data["data"][r["raw_demo"]]["actions"][:]
            p=ALIGN.parent/r["source_input"]
            assert sha(p)==r["source_input_sha256"]
            with np.load(p,allow_pickle=False) as trusted:
                np.testing.assert_array_equal(raw[trusted["raw_frames"]],trusted["expert_actions"])
            cmds=raw[1:,6]
            observation=poses[e]
            monitor=decision(cmds,observation,top,detector,floor)
            outcomes=label["labels"]
            contact=min((l["contact_step"] for l in outcomes),default=None)
            supported=bool(floor is not None and monitor is not None and contact is not None and
                           monitor["close"]<=contact<len(cmds) and np.all(cmds[monitor["close"]:contact+1]==1))
            result.append(dict(task=task,episode=e,contact=contact,check=monitor,supported=supported))
    out.mkdir()
    write(out/"verified.json",dict(task=task,fit=sha(FIT),source=sha(extract.LOCK),rows=result,plus_training_inputs=0))
    print(task,len(result),sum(r["supported"] for r in result),flush=True)


def report(out):
    all_rows=[]
    inputs={}
    scopes={}
    eligible=[]
    for task in range(10):
        p,=HERE.glob(f"clean_{task}_CPU_*/verified.json")
        d=read(p)
        assert d["task"]==task and d["fit"]==sha(FIT) and d["source"]==sha(extract.LOCK)
        assert d["plus_training_inputs"]==0
        rows=d["rows"]
        trusted=sum(r["supported"] for r in rows)
        interruptions=sum(bool(r["check"] and r["check"]["would_return"]) for r in rows)
        scopes[task]=dict(episodes=len(rows),verified_clean_acquisitions=trusted,interruptions=interruptions)
        if trusted>=5 and interruptions==0:
            eligible.append(task)
        inputs[str(p)]=sha(p)
        all_rows.extend(rows)
    assert len(all_rows)==len({r["episode"] for r in all_rows})==70
    write(out,dict(inputs=inputs,fit=sha(FIT),eligible=eligible,counts=scopes,plus_training_inputs=0))
    print("Qualified clean task contexts",eligible,scopes,flush=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("task","summarize"))
    parser.add_argument("out",type=Path)
    parser.add_argument("task",nargs="?",type=int)
    a=parser.parse_args()
    if a.mode=="task":
        task_run(a.task,a.out)
    else:
        report(a.out)
