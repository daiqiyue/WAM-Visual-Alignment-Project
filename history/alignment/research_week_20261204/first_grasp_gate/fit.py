"""Fit first-closure aperture floors exclusively on original clean expert episodes."""

from collections import defaultdict
from pathlib import Path

import numpy as np

from ..acquisition_release.detector import HERE as ACQUISITION
from ..camera_geometry_gate.qualify import read,sha,write
from ..layout_support_diagnostic.closure_timing import read_bank
from ..residual_goal_readout.handoff_budget import BANK
from .monitor import CAP,PACKET,check_window,prediction

HERE=Path(__file__).resolve().parent
FIT=HERE/"fit.json"
DETECTOR=ACQUISITION/"detector.json"
POSES=HERE.parent/"causal_approach/CPU_7551412"


def aperture_training():
    model=read(DETECTOR)
    proven=read(ACQUISITION/"clean_verified.json")
    assert proven["detector"]==sha(DETECTOR) and proven["fit_episodes"]==228
    assert all(sha(Path(p))==h for p,h in model["sources"].items())
    banks,events,evidence=read_bank()
    assert sum(map(len,banks.values()))==308
    samples=[]
    bounds={}
    files={str(p):h for p,h in evidence.items()}
    for t in range(10):
        pose_file=POSES/f"task_{t}.json"
        pose_hash=sha(pose_file)
        assert pose_hash==read(POSES/f"receipt_{t}.json")["sha256"]
        files[str(pose_file)]=pose_hash
        b=banks[t]
        cap=min(CAP,(min(map(len,b.values()))-PACKET)//PACKET*PACKET)
        bounds[t]=cap
        for row in read(pose_file):
            e=row["episode"]
            if row["split"]!="train":
                continue
            labels=events[t][e]["labels"]
            if not labels:
                continue
            contact=min(r["contact_step"] for r in labels)
            first_roles={r["target"] for r in labels if r["contact_step"]==contact}
            if len(first_roles)!=1:
                continue
            window=check_window(b[e],cap)
            if window is None:
                continue
            close,check=window
            if contact<close or contact>=len(b[e]) or not np.all(b[e][close:contact+1]==1):
                continue
            history=row["observations"][:check//PACKET+1]
            result=prediction(history,close,check,model)
            samples.append(dict(result,task=t,episode=e,close=close,check=check,contact=contact))
    by=defaultdict(list)
    for r in samples:
        by[r["task"]].append(r["aperture_m"])
    floors={t:float(np.quantile(v,.05,method="lower")) for t,v in by.items() if len(v)>=10}
    assert floors
    files.update({str(p):sha(p) for p in (DETECTOR,ACQUISITION/"clean_verified.json",HERE/"protocol.md",
                                          Path(__file__),HERE/"monitor.py")})
    claims=dict(sources=files,detector=str(DETECTOR),training_queries=308,retained=len(samples),floors=floors,
                counts={t:len(v) for t,v in by.items()},horizons=bounds,rows=samples,plus_training_inputs=0)
    write(FIT,claims)
    print("Clean first-grasp evidence",len(samples),claims["counts"],bounds,flush=True)


if __name__=="__main__":
    aperture_training()
