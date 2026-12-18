"""Characterize paired sensor residuals without changing either deployed filter."""

from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from v33.common import now,sha,write
from v386_clean_sensor_calibration.initial_diagnostic import ANCHOR,observation
from . import screen


def centered_cosine(a,b):
    a = a-a.mean(); b = b-b.mean()
    return float(np.dot(a.ravel(),b.ravel())/max(np.linalg.norm(a)*np.linalg.norm(b),1e-10))


def blur_diagnostic(reference,image):
    delta=image-reference
    power=float(np.mean(delta**2)); assert power>0
    trial=[]
    for sigma in (.9,2.,4.5,9.):
        direction=cv2.GaussianBlur(reference,(0,0),sigma)-reference
        weight=float(np.clip(np.sum(delta*direction)/max(np.sum(direction**2),1e-8),0.,1.))
        ratio=float(np.mean((delta-weight*direction)**2)/power)
        trial.append((ratio,sigma,weight))
    ratio,sigma,weight=min(trial)
    return dict(reference_sigma=sigma,mixture=weight,unexplained_fraction=ratio)


def run():
    """Compare all 20 variants on the two original initializations."""
    cv2.setNumThreads(1)
    artifact=screen.artifact()
    inputs=[ANCHOR/f"verified_shard{i}.json" for i in range(7)]
    refs=[r for f in inputs for r in screen.read(f)["rows"]]
    original={(r["task_index"],r["init_state_id"]):observation(r) for r in refs if r["category"]=="Clean"}
    variants=defaultdict(list)
    for r in refs:
        if r["category"]=="Sensor Noise":
            variants[(r["task_index"],r["perturbation"])].append(r)
    assert len(variants)==20 and all({a["init_state_id"] for a in v}=={7,8} for v in variants.values())
    actual_rows=[]; hypothesis=[]
    for (task,label),twice in variants.items():
        frames=[]
        for r in sorted(twice,key=lambda a:a["init_state_id"]):
            visual,text,guard,h=observation(r)
            standard,clean_text,ref,ref_hash=original[task,r["init_state_id"]]
            assert text==clean_text and all(guard[k]==ref[k] for k in ("post_warmup_simulator_state_sha256","proprio_sha256"))
            x,y=[z.astype(np.float32).mean(-1) for z in (standard,visual)]
            residual=y-x
            frames.append(residual)
            hypothesis.append(dict(case=r["case_id"],blur_only=blur_diagnostic(x,y),
                                   residual_vs_clean_luma=centered_cosine(residual,x),
                                   observed_hash=h,clean_hash=ref_hash))
        actual_rows.append(dict(task=task,variant=label,cases=[r["case_id"] for r in twice],
                                same_camera_residual_cosine=centered_cosine(*frames)))
    assert len(hypothesis)==40
    values=np.array([x["same_camera_residual_cosine"] for x in actual_rows])
    summary=dict(variants=20,states=40,median_same_variant_residual_cosine=float(np.median(values)),
                 variants_above_half=int((values>.5).sum()),
                 median_fraction_not_explained_by_blur=float(np.median([r["blur_only"]["unexplained_fraction"] for r in hypothesis])),
                 median_abs_residual_vs_clean=float(np.median([abs(r["residual_vs_clean_luma"]) for r in hypothesis])))
    dest=screen.BASE/"sensor_residual_diagnostic.json"; assert not dest.exists()
    write(dest,dict(utc=now(),scope="paired exposed sensor inputs only, oracle analysis after fitting locked",
                    calibration_sha256=sha(artifact),sources={str(f):sha(f) for f in inputs},
                    summary=summary,repeated_variants=actual_rows,state_rows=hypothesis,new_rollouts=0,optimizer_updates=0))
    print(summary,flush=True)


if __name__=="__main__":
    run()
