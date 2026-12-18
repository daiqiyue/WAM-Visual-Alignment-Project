"""Count clean mask annotations that exactly match the locked spatial training windows."""

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from v33.common import ROOT, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v201_clean_foreground_support import masks
from v227_clean_metric_geometry.depth import read
from v331_current_spatial_edges import train
from v337_spatial_pregrasp_transfer.probe import edge_weights


BASE=Path(__file__).resolve().parent
VIEWS=("image","wrist_image")
SPLIT=ROOT/"dataset_split_v3.json"


def inspect():
    trainplan=train.checked()
    sources=[train.PLAN,SPLIT,Path(__file__)]
    verified=masks.BASE/"verified.json"
    p=read(verified)
    assert p["plan"]==masks.checked()["identity_sha256"] and p["original_clean_only"]
    assert p["new_policy_rollouts"]==p["policy_updates"]==0
    slurm_done(read(masks.BASE/"endpoint_rescue_submission.json")["audit"])
    sources.append(verified)
    split={r["episode_index"]:r for r in read(SPLIT)["episodes"]}
    grids={}
    for filename,digest in p["sources"].items():
        assert sha(filename)==digest
        rec=read(filename)
        assert rec["plan"]==p["plan"] and sha(rec["coverage"])==rec["coverage_sha256"]
        sources.extend((Path(filename),Path(rec["coverage"])))
        with np.load(rec["coverage"],allow_pickle=False) as f:
            dense=f["coverage"]
        assert dense.shape==(len(rec["rows"]),196) and dense.dtype==np.uint16
        for row,grid in zip(rec["rows"],dense,strict=True):
            episode=split[row["episode"]]
            assert episode["split"]==row["split"] and episode["task_index"]==rec["task"]
            if episode["split"] not in ("train","validation"):
                continue
            assert 0<=row["frame"]<episode["length"]
            key=(row["episode"],row["frame"])
            union=grids.setdefault(key,np.zeros((2,196),dtype=np.uint16))
            i=VIEWS.index(row["camera"])
            np.maximum(union[i],grid,out=union[i])
    scopes={"labelled_train":[key for key in grids if split[key[0]]["split"]=="train"],
            "labelled_validation":[key for key in grids if split[key[0]]["split"]=="validation"]}
    draws=[(s["window"]["episode_index"],s["window"]["frame"]) for s in trainplan["schedule"]]
    scopes["same_frame_updates"]=[key for key in draws if key in grids]
    scopes["same_frame_unique"]=sorted(set(scopes["same_frame_updates"]))
    assert len(draws)==5000
    scopes["same_frame_first750"]=[key for key in draws[:750] if key in grids]
    results={}
    for scope,keys in scopes.items():
        by_task=Counter()
        by_task_episode=defaultdict(set)
        by_phase=Counter()
        view_count=Counter()
        edge_support=[]
        for key in keys:
            episode=split[key[0]]
            task=episode["task_index"]
            by_task[task]+=1
            by_task_episode[task].add(key[0])
            by_phase[int(3*key[1]//episode["length"])]+=1
            w=edge_weights(grids[key].reshape(2,14,14).astype(float)/65535.)["target"]
            for k,name in enumerate(VIEWS):
                if w[k].sum()>0:
                    view_count[name]+=1
            edge_support.append(100*w.mean(1))
        assert keys and np.isfinite(edge_support).all()
        results[scope]=dict(windows=len(keys),episodes=len({a for a,b in keys}),task_counts=by_task,
                            task_episode_counts={k:len(v) for k,v in by_task_episode.items()},
                            phase_counts=by_phase,view_counts=view_count,
                            median_weighted_target_edge_percent=np.median(edge_support,axis=0).tolist())
    assert not {k[0] for k in scopes["labelled_train"]}&{k[0] for k in scopes["labelled_validation"]}
    dest=BASE/"verified.json"
    assert not dest.exists()
    write(dest,dict(utc=now(),original_clean_only=True,no_fit_or_ood_read=True,updates=0,
          all_locked_updates=len(draws),results=results,sources={str(f):sha(f) for f in sources}))
    print(results,flush=True)


if __name__=="__main__":
    inspect()
