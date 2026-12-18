"""Measure natural phase-disagreement pairs without opening any benchmark evaluation case."""
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from continue_native import write, filehash
from visual_fit_cpu import data
from gate import FEATURES, FIRST

HERE = Path(__file__).resolve().parent
LIMITS = (32, .04, .35, .012)


def matches(rows, include):
    groups = defaultdict(list)
    for i in np.flatnonzero(include).tolist():
        row = rows[i]
        groups[(row["task"], tuple(row["role"]))].append(i)
    output = []
    for group in groups.values():
        pos = [i for i in group if rows[i]["detached"]]
        neg = [i for i in group if not rows[i]["detached"]]
        if not (pos and neg):
            continue
        p, q = (np.asarray([rows[i]["pose"] for i in seq]) for seq in (pos, neg))
        assert p.shape[1] == q.shape[1] == 8
        a, b = (Rotation.from_rotvec(x[:,3:6]).as_quat() for x in (p,q))
        rot = 2*np.arccos(np.clip(np.abs(a @ b.T), 0, 1))
        space = np.linalg.norm(p[:,None,:3]-q[None,:,:3],axis=2)
        jaw = np.linalg.norm(p[:,None,6:]-q[None,:,6:],axis=2)
        time = np.abs(np.array([rows[i]["frame"] for i in pos])[:,None] -
                      np.array([rows[i]["frame"] for i in neg])[None,:])
        clean = np.array([rows[i]["episode"] for i in pos])[:,None] != np.array([rows[j]["episode"] for j in neg])[None,:]
        distances = np.stack([time,space,rot,jaw],axis=-1)/np.asarray(LIMITS)
        allowed = clean & (distances<=1).all(-1)
        dist = np.where(allowed,np.sum(distances**2,axis=-1),np.inf)
        best = dist.argmin(-1)
        for k,m in enumerate(best):
            if allowed[k,m]:
                output.append(dict(positive=pos[k],negative=neg[m],distances=distances[k,m].tolist()))
    return output


def summary(pool, rows):
    all_episodes = set()
    volume = Counter()
    for pair in pool:
        first,second = (rows[pair[k]] for k in ("positive","negative"))
        assert first["detached"] and not second["detached"]
        assert (first["task"],first["role"],first["split"])==(second["task"],second["role"],second["split"])
        assert first["episode"]!=second["episode"] and max(pair["distances"])<=1
        volume[str(first["task"])] += 1
        all_episodes.update((first["episode"],second["episode"]))
    return dict(pairs=len(pool),episodes=len(all_episodes),per_task=dict(volume),
                two_primary_first_role_pairs=sum(rows[p["positive"]]["task"] in (0,1)
                                                and tuple(rows[p["positive"]]["role"])==FIRST for p in pool))


def main():
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    job = os.environ["SLURM_JOB_ID"]
    rows,train,*_ = data(FEATURES)
    assert set(r["episode"] for r, use in zip(rows,train,strict=True) if use).isdisjoint(
        r["episode"] for r, use in zip(rows,train,strict=True) if not use)
    train_pairs, val_pairs = matches(rows,train), matches(rows,~train)
    result = {split:summary(seq,rows) for split,seq in (("train",train_pairs),("validation",val_pairs))}
    write(HERE/f"support_{job}.json",dict(sources={f:filehash(HERE/f) for f in ("protocol.md","support.py")},
                 features=filehash(FEATURES/"verified.json"), limits=list(LIMITS), counts=result,
                 train=train_pairs,validation=val_pairs,protected_cases_read=0,plus_inputs=0))
    print(result)


if __name__ == "__main__":
    main()
