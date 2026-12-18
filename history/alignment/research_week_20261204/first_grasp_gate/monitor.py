"""First persistent gripper closure observed from the action history."""

import numpy as np

from ..acquisition_release import detector as acquisition

PACKET=8
WAIT=16
CAP=160


def check_window(commands,limit):
    closed=np.asarray(commands)>0
    tail=0
    for step,on in enumerate(closed[:limit],1):
        tail=tail+1 if on else 0
        if step%PACKET==0 and tail>=WAIT:
            return step-tail,step
    return None


def prediction(history,begin,check,model):
    history=np.asarray(history)
    assert history.ndim==2 and history.shape[1]==8 and PACKET*(len(history)-1)==check
    observed=[acquisition.probability(model,acquisition.features(history[:tick//PACKET+1]))
              for tick in range(PACKET,check+1,PACKET) if tick>begin]
    assert observed
    poses=history[-1]
    return dict(aperture_m=float(poses[6]-poses[7]),peak_acquisition=float(max(observed)),
                declared=bool(max(observed)>=model["settings"]["observed"]))


def decision(commands,history,limit,model,floor):
    check=check_window(commands,limit)
    if not check:
        return None
    start,tick=check
    certificate=prediction(history[:tick//PACKET+1],start,tick,model)
    return dict(certificate, close=start,tick=tick,
                would_return=floor is not None and certificate["aperture_m"]<floor and not certificate["declared"])
