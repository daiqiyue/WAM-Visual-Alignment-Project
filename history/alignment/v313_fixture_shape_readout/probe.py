"""Test static spatial gradient cues against current/past proprioception and time."""
from pathlib import Path
import os
import numpy as np
from scipy.ndimage import gaussian_filter

from v33.common import now, sha, write
from v128_clean_motion_prior.retrieval import pose, motion
from v182_joint_object_localization.probe import ridge, predict, weight_by_episode
from v227_clean_metric_geometry.depth import read
from v311_fixture_stage_visual_readout import readout

BASE=Path(__file__).resolve().parent
ARMS=("proprio_time","external_shape","wrist_shape","both_shapes")


def cell_histogram(rgb):
    assert rgb.ndim==3 and rgb.shape[-1]==3 and rgb.dtype==np.uint8
    luminance=rgb.astype(np.float32)@np.array([.299,.587,.114],dtype=np.float32)
    blocks=[]
    for sigma in (1.,3.):
        dy,dx=np.gradient(gaussian_filter(luminance,sigma))
        magnitude=np.hypot(dx,dy)
        coordinate=(np.arctan2(dy,dx)%np.pi)*(8/np.pi)
        left=np.floor(coordinate).astype(int)
        mix=coordinate-left
        angle=left%8
        ny,nx=rgb.shape[:2]
        cells=4*(4*np.arange(ny)//ny)[:,None]+(4*np.arange(nx)//nx)[None,:]
        bins=np.bincount((8*cells+angle).ravel(),weights=(magnitude*(1-mix)).ravel(),minlength=128)
        bins+=np.bincount((8*cells+(angle+1)%8).ravel(),weights=(magnitude*mix).ravel(),minlength=128)
        bins=bins.reshape(16,8)
        normalized=bins/(np.sum(bins,axis=1,keepdims=True)+1e-6)
        blocks.append(normalized.ravel())
    return np.concatenate(blocks)


def score(samples,features,key,eligible):
    ii=np.array([i for i,r in enumerate(samples) if eligible(r)])
    train,val=(ii[[samples[i]["split"]==partition for i in ii]] for partition in ("train","validation"))
    raw=np.asarray([r[key] for r in samples],dtype=float)
    episodes=np.array([r["episode"] for r in samples])
    assert not set(episodes[train]) & set(episodes[val])
    groups=np.unique(episodes[val])
    if key!="current_gap":
        assert set(raw[train])==set(raw[val])=={0,1}
    results={}
    for arm,features_one in features.items():
        model=ridge(features_one[train],raw[train,None],weight_by_episode(episodes[train]),.7)
        estimated=predict(features_one[val],model)[:,0].clip(0,1)
        delta=estimated-raw[val]
        loss=np.abs(delta) if key=="current_gap" else np.square(delta)
        results[arm]=np.array([loss[episodes[val]==i].mean() for i in groups])
    rng=np.random.default_rng(313)
    draws=rng.integers(0,len(groups),(10000,len(groups)))
    return dict(fit_episodes=len(set(episodes[train])),held_episodes=len(groups),held_windows=len(val),
                metric="MAE" if key=="current_gap" else "Brier",
                results={k:dict(mean=float(v.mean()),delta95=np.quantile(
                    (v-results[ARMS[0]])[draws].mean(1),[.025,.975]).tolist()) for k,v in results.items()})


def run():
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
    plan=readout.checked()
    parent=(readout.BASE/"submission.txt").read_text().splitlines()[0]
    expected={2,8}
    sources={}
    rows={}
    for task,job in readout.labels.slurm(parent).items():
        source=readout.BASE/f"CPU_{job}_t{task}/completed.json"
        receipt=read(source)
        samples=plan["tasks"][str(task)]["samples"]
        assert receipt["plan"]==plan["identity_sha256"] and receipt["sample_count"]==len(samples)
        assert sha(receipt["archive"])==receipt["archive_sha256"]
        sources[str(source)]=sha(source)
        with np.load(receipt["archive"],allow_pickle=False) as a:
            position=pose(a["states"]); history=motion(a["states"],a["past"])
            time=np.array([r["raw_frame"] for r in samples])/520
            base=np.c_[time,time**2,time**3,position,history]
            ext,wrist=(np.stack([cell_histogram(x) for x in a[view]]) for view in ("images","wrists"))
        inputs=dict(zip(ARMS,(base,np.c_[base,ext],np.c_[base,wrist],np.c_[base,ext,wrist]),strict=True))
        rows[str(task)]=dict(gap=score(samples,inputs,"current_gap",lambda _:True),
            pending=score(samples,inputs,"post_placement_open",lambda _:True),
            closing=score(samples,inputs,"approach_witnessed",lambda r:r["post_placement_open"] and not r["censor_negative"]))
        expected.remove(task)
    assert not expected
    write(BASE/"verified.json",dict(utc=now(),plan=plan["identity_sha256"],original_clean_only=True,
        heldout_labels_used_only_for_scoring=True,new_policy_updates=0,new_rollouts=0,source_sha256=sources,results=rows))
    print(rows,flush=True)


if __name__=="__main__":
    run()
