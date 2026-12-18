"""Change only the elapsed-step scalar in the existing clean holdout inputs."""
from collections import Counter
import json
import os
from pathlib import Path

import numpy as np

from continue_native import filehash, read, write
from gate import ARMS, FEATURES, FIRST, FIT, HERE, SEEDS
from run import LOCK
from visual_fit_cpu import data


def run():
    import torch
    from torch import nn

    assert os.environ.get("SLURM_JOB_ID") and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    torch.set_num_threads(2)
    heads = torch.load(FIT/"heads.pt", map_location="cpu", weights_only=True)
    fit = read(FIT/"verified.json")
    assert filehash(FIT/"heads.pt") == fit["heads"]
    plan = read(LOCK)
    rows, train, pose, vision, truth, _ = data(FEATURES)
    valid = [r for r in rows if r["split"]=="validation"]
    subset = np.array([r["task"] in (0,1) and tuple(r["role"])==FIRST and 32<=r["frame"]<=MAX_STEP
                       for r in valid])
    used = [r for r,keep in zip(valid,subset,strict=True) if keep]
    ctr = Counter(r["episode"] for r in used)
    weight = np.array([1/ctr[r["episode"]] for r in used])
    prior = pose[~train][subset]
    vis = vision[~train][subset]
    labels = truth[~train][subset,1]
    out = {}
    with np.load(FIT/"predictions.npz",allow_pickle=False) as saved, torch.no_grad():
        for arm in ARMS:
            x = prior if arm=="pose" else np.c_[prior,vis]
            slopes = {}
            for shift in (-32,0,32):
                moved = x.copy()
                moved[:,8] += shift/520
                ensemble = []
                for i,seed in enumerate(SEEDS):
                    record = heads[f"{seed}/{arm}"]
                    net = nn.Sequential(nn.Linear(x.shape[1],96),nn.GELU())
                    net.load_state_dict(record["network"])
                    phase = nn.Linear(96,2)
                    phase.load_state_dict(record["phase"])
                    center,scale = (t.numpy() for t in record["normalization"])
                    prediction = phase(net(torch.as_tensor(((moved-center)/scale).astype(np.float32)))).sigmoid().numpy()
                    if shift==0:
                        np.testing.assert_allclose(prediction,saved[arm][i,subset,:],rtol=1e-6,atol=2e-7)
                    ensemble.append(prediction[:,1])
                slopes[shift] = np.mean(ensemble,axis=0)
            baseline = slopes[0]
            cutoff=plan["thresholds"][arm]["threshold"]
            def stats(p):
                flipped=(p>=cutoff)!=(baseline>=cutoff)
                return dict(brier=float(np.average((p-labels)**2,weights=weight)),
                            mean_probability_change=float(np.average(p-baseline,weights=weight)),
                            decisions_changed=float(np.average(flipped,weights=weight)))
            out[arm] = {str(shift):stats(pred) for shift,pred in slopes.items()}
    write(HERE/f"time_readback_{os.environ['SLURM_JOB_ID']}.json",
          dict(cases=len(ctr),frames=len(labels),positive=int(labels.sum()),scope="original clean held-out first-role frames",
               model_fit=filehash(FIT/"verified.json"),lock=filehash(LOCK), protected_cases_read=0,
               procedure="only elapsed input changed; no rendered, augmented, or future data",arms=out))
    print(json.dumps(out,indent=2))


MAX_STEP=520-32

if __name__=="__main__":
    run()
