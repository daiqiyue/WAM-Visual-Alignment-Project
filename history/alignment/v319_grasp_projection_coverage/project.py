"""Convert verified grasp lead-in positions to the native dual-camera pixel convention."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np

from v33.common import ROOT, now, sha, write
from v153_clean_stereo_tracks.geometry import pixels
from v227_clean_metric_geometry.depth import read
from v309_clean_fixture_label_pool.labels import slurm
from v318_original_grasp_events import labels

BASE=Path(__file__).resolve().parent
AXES=ROOT/"alignment/v142_projected_grasp/dataset_pixel_axes.json"


def one(point,camera):
    rotation=np.asarray(camera["rotation"],dtype=float)
    position=np.asarray(camera["position"],dtype=float)
    np.testing.assert_allclose(rotation.T@rotation,np.eye(3),atol=1e-6,rtol=0)
    assert np.all(np.isfinite(point)) and np.linalg.det(rotation)>0 and 0<camera["fovy"]<180
    xy,d=pixels(np.asarray(point)[None],(position,rotation),camera["fovy"])
    x128=(xy[0]+.5)*.5-.5
    inside=bool(d[0]>0 and np.all((-0.5<=x128)&(x128<127.5)))
    return dict(name=camera["name"],in_frame=inside,depth=float(d[0]),pixel_128=x128.tolist() if inside else None)


def run(parent):
    test=one([0,0,-1],dict(name="test",position=[0,0,0],rotation=np.eye(3).tolist(),fovy=45))
    assert test["in_frame"] and test["pixel_128"]==[63.5,63.5]
    assert not one([0,0,1],dict(name="test",position=[0,0,0],rotation=np.eye(3).tolist(),fovy=45))["in_frame"]
    axes=read(AXES)
    assert axes["signs"]==[-1,-1] and axes["only_original_clean_images"]
    p=labels.checked()
    published=labels.BASE/"verified.json"
    ledger=read(published)
    jobs=slurm(parent)
    assert set(jobs)==set(range(10)) and ledger["plan"]==p["identity_sha256"]
    rows,table=[],{}
    for t,j in jobs.items():
        source=labels.BASE/f"CPU_{j}_t{t}/completed.json"
        assert ledger["sources"][str(source)]==sha(source)
        info=read(source)
        for a in info["rows"]:
            for r in a["labels"]:
                cams=[one(r["world_point"],cam) for cam in r["cameras"]]
                assert [q["name"] for q in cams]==list(labels.VIEWS)
                assert r["contact_step"]-r["current"]==r["lead"]
                assert 0<=r["motion_step"]-r["contact_step"]<=labels.HORIZON
                rows.append(dict(task=t,episode=a["episode"],split=a["split"],raw_demo=a["raw_demo"],
                    frame=r["current"],target=r["target"],lead=r["lead"],views=cams))
    assert len(rows)==len({(q["episode"],q["frame"],q["lead"]) for q in rows})
    for t in range(10):
        table[str(t)]={}
        for s in ("train","validation"):
            for lead in labels.LEADS:
                matching=[r for r in rows if r["task"]==t and r["split"]==s and r["lead"]==lead]
                c=Counter(tuple(v["in_frame"] for v in r["views"]) for r in matching)
                table[str(t)][f"{s}_{lead}"]=dict(labels=len(matching),episodes=len({r["episode"] for r in matching}),
                    external=c[True,False]+c[True,True],wrist=c[False,True]+c[True,True],both=c[True,True],neither=c[False,False])
    write(BASE/"verified.json",dict(utc=now(),source_sha256=sha(published),axes_sha256=sha(AXES),
        only_original_clean=True,in_frame_is_geometric_not_visibility=True,
        no_training_or_rollouts=True,metrics=table,rows=rows))
    print("GRASP_PROJECTIONS",len(rows),flush=True)


if __name__=="__main__":
    q=ArgumentParser(description=__doc__)
    q.add_argument("parent")
    run(q.parse_args().parent)
