"""Calibrate donor-relative empty-grasp evidence from original clean trajectories."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..acquisition_release import detector as acquisition
from ..camera_geometry_gate.qualify import read, sha, write
from ..residual_goal_readout import oracle

HERE = Path(__file__).resolve().parent
DETECTOR = acquisition.HERE/"detector.json"
PACKET = 8
WAIT = 16
MIN_SUPPORT = 10
LOW_QUANTILE = .05


def window(commands):
    grip = np.asarray(commands)[:,6]
    openings = np.flatnonzero((grip[1:] == -1) & (grip[:-1] == 1)) + 1
    if not len(openings):
        return None
    release = int(openings[-1])
    previous = np.flatnonzero(grip[:release] == -1)
    close = int(previous[-1])+1 if len(previous) else 0
    check = PACKET*((close+WAIT+PACKET-1)//PACKET)
    if not close or not check < release:
        return None
    assert np.all(grip[close:release] == 1)
    return close,check,release


def aperture(pose):
    return float(pose[6]-pose[7])


def assess(donor, detector):
    timing = window(donor["cmd"])
    if not timing:
        return None
    close,check,release = timing
    poses = [p for p in donor["pose"][:check+1:PACKET]]
    values = [acquisition.probability(detector, acquisition.features(poses[:i+1]))
              for i in range(len(poses)) if PACKET*i > close]
    assert values and len(poses) == check//PACKET+1
    return dict(close=close, check=check, release=release, aperture_m=aperture(poses[-1]),
                acquired_at_check=max(values) >= detector["settings"]["observed"])


def fit(out):
    prior = read(DETECTOR)
    complete = read(acquisition.HERE/"clean_verified.json")
    assert complete["detector"] == sha(DETECTOR)
    assert complete["fit_episodes"]==228
    assert all(sha(Path(p))==h for p,h in prior["sources"].items())
    receipt=read(oracle.TERMINAL)
    assert receipt["unique_training_episodes"]==308 and receipt["plus_inputs"]==0
    files=[DETECTOR,acquisition.HERE/"clean_verified.json",Path(acquisition.__file__),oracle.TERMINAL,
           Path(oracle.__file__),oracle.HERE/"handoff_budget.py",Path(__file__),HERE/"protocol.md"]
    support=defaultdict(dict)
    attempts=[]
    fit_episodes=set()
    for task in range(10):
        folder=oracle.BANK/f"task_{task}"
        archive=folder/"library.npz"
        bank=read(folder/"verified.json")
        assert sha(archive)==bank["bank"]
        fit_episodes.update(bank["train_ids"])
        files.extend((archive,folder/"verified.json"))
        for goal,donors in oracle.donor_fragments(task).items():
            key=f"{task}/{goal[1]}"
            for donor in donors:
                measured=assess(donor,prior)
                assert donor["e"] in bank["train_ids"] and donor["e"] not in bank["val_ids"]
                if measured is None:
                    continue
                e=donor["e"]
                width=measured["aperture_m"]
                assert np.isfinite(width)
                support[key][e]=min(width,support[key].get(e,width))
                attempts.append(dict(task=task, goal=goal, episode=e, donor=[donor["start"],donor["stop"]],**measured))
    assert len(fit_episodes)==308
    floors={key:float(np.quantile(list(values.values()),LOW_QUANTILE,method="lower"))
            for key,values in support.items() if len(values)>=MIN_SUPPORT}
    assert floors and all(np.isfinite(list(floors.values())))
    for a in attempts:
        k=f"{a['task']}/{a['goal'][1]}"
        a["would_abort"]=k in floors and a["aperture_m"]<floors[k] and not a["acquired_at_check"]
    out.mkdir()
    rows=out/"calibration_rows.json"
    write(rows,attempts)
    write(out/"calibration.json",dict(sources={str(p):sha(p) for p in files}, original_training_episodes=len(fit_episodes),
        supporting_episodes=len({a["episode"] for a in attempts}), floors_m=floors, support={k:len(v) for k,v in support.items()},
        clean_abort_episodes=len({a["episode"] for a in attempts if a["would_abort"]}), waits=WAIT,
        clean_rows=sha(rows), detector=str(DETECTOR), plus_training_inputs=0))
    print(len(attempts),"clean placement checks;",len(floors),"supported object contexts",flush=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    fit(parser.parse_args().out)
