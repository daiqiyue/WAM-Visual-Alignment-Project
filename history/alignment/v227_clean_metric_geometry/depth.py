"""Collect texture-independent camera depth labels from strictly registered original clean replays."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
from unittest.mock import patch

import numpy as np

from v33.common import ROOT, digest, now, sha, write


BASE=Path(__file__).resolve().parent
PLAN=BASE/"plan.json"
SOURCE=ROOT/"alignment/v222_clean_surface_coverage/verified.json"
REPLAY=ROOT/"alignment/v217_visual_proprio_reliability/static_context/population/plan.json"
REGISTRY=ROOT/"alignment/v164_clean_object_registration/probe.py"
VENDOR=ROOT/"phase1/vendor/LIBERO"
VIEWS={"agentview":"image","robot0_eye_in_hand":"wrist_image"}
SHARDS=4
RAYS=256
GRID=14
HIT_FRACTION=.75


def read(path):
    return json.loads(Path(path).read_bytes())


def row_key(row):
    return tuple(row[k] for k in ("episode","frame","view"))


def freeze():
    assert not PLAN.exists()
    scope=read(SOURCE)
    original=read(REPLAY)
    assert scope["identity_sha256"]==digest({k:v for k,v in scope.items() if k!="identity_sha256"})
    assert scope["original_clean_only"] and original["original_clean_only"]
    actual={row_key(row):(row["split"],row["task"]) for rows in scope["eligible_masks"].values() for row in rows}
    by_episode=defaultdict(lambda:defaultdict(list))
    for (episode,frame,view), _ in sorted(actual.items()): by_episode[episode][frame].append(view)
    groups=[]
    seen=set()
    for task in original["tasks"]:
        cases=[]
        for case in task["cases"]:
            episode=case["replay"]["episode"]
            scheduled=by_episode.get(episode)
            if not scheduled: continue
            assert all(actual[episode,frame,view]==(case["replay"]["split"],task["task"])
                       and view in case["frames"][str(frame)] for frame,views in scheduled.items() for view in views)
            cases.append(dict(case,frames={str(frame):views for frame,views in sorted(scheduled.items())}))
            seen.add(episode)
        assert cases
        groups.append(dict(task,cases=cases))
    assert seen==set(by_episode) and len(groups)==10
    bins=[[] for _ in range(SHARDS)]
    loads=[0]*SHARDS
    for task in sorted(groups,key=lambda row:(-len(row["cases"]),row["task"])):
        target=min(range(SHARDS),key=loads.__getitem__)
        bins[target].append(task)
        loads[target]+=len(task["cases"])
    files=(SOURCE,REPLAY,REGISTRY,Path(__file__),BASE/"LABEL_GPU.sbatch",BASE/"PILOT_GPU.sbatch",BASE/"AUDIT_CPU.sbatch")
    scope=dict(utc=now(),only_original_clean=True,shards=bins,selected_views=len(actual),
               source_labels=read(SOURCE)["identity_sha256"],
               source_sha256={str(p):sha(p) for p in files},images_saved=0,policy_updates=0,new_scored_rollouts=0,
               disk_team_writes=0,depth_dimensions=[14,14],quantiles=[.20,.50,.80],min_rays_with_geometry=HIT_FRACTION)
    scope["identity_sha256"]=digest(scope)
    write(PLAN,scope)
    print("CLEAN_METRIC_DEPTH_PLAN",len(actual),loads,scope["identity_sha256"],flush=True)


def metrics(depth,hit):
    """Reduce the two original image axes to fixed spatial cells without mixing depths across invalid rays."""
    assert depth.shape==hit.shape==(RAYS,RAYS) and hit.dtype==np.bool_
    bounds=(np.arange(GRID+1)*RAYS)//GRID
    quantiles=np.full((GRID**2,3),np.nan,dtype=np.float32)
    support=np.zeros(GRID**2,dtype=np.float32)
    image=depth[::-1,::-1]
    geom=hit[::-1,::-1]
    for j in range(GRID):
        for i in range(GRID):
            block=(slice(bounds[j],bounds[j+1]),slice(bounds[i],bounds[i+1]))
            good=geom[block]
            tile=j*GRID+i
            support[tile]=good.mean()
            if support[tile]>=HIT_FRACTION:
                quantiles[tile]=np.quantile(image[block][good],[.2,.5,.8])
    return quantiles,support


def physical_geometry_residual(sim,camera_name,seg,metres,geom_type,plane_type,box_type):
    """Back-project known fixed planar and box hits, checking geometry in world metres."""
    model,data=sim.model,sim.data
    ident=model.camera_name2id(camera_name)
    matrix=data.cam_xmat[ident].reshape(3,3)
    center=data.cam_xpos[ident]
    focal=.5*RAYS/np.tan(np.deg2rad(.5*model.cam_fovy[ident]))
    residual=[]
    for name in ("floor","table_visual","wall_left_visual","wall_right_visual","wall_front_visual","wall_rear_visual"):
        if name not in model.geom_names: continue
        gid=model.geom_name2id(name)
        typ=model.geom_type[gid]
        if typ not in (plane_type,box_type): continue
        y,x=np.where((seg[:,:,0]==geom_type)&(seg[:,:,1]==gid))
        if len(x)<48: continue
        indices=np.linspace(0,len(x)-1,num=min(len(x),128),dtype=np.int64)
        x,y=x[indices],y[indices]
        d=metres[y,x]
        ray=np.stack(((x+.5-RAYS*.5)/focal,(y+.5-RAYS*.5)/focal,-np.ones(len(x))),axis=1)
        world=(ray*d[:,None])@matrix.T+center
        geom=(world-data.geom_xpos[gid])@data.geom_xmat[gid].reshape(3,3)
        distance=abs(geom[:,2]) if typ==plane_type else abs((abs(geom)-model.geom_size[gid]).max(axis=1))
        residual.extend(distance.tolist())
    if not residual: return None
    q=float(np.quantile(residual,.95))
    assert np.isfinite(q) and q<.003,(camera_name,q,len(residual))
    return dict(hits=len(residual),p95_metres=q)


def capture_case(env,case,task):
    from mujoco import mjtGeom,mjtObj
    from robosuite.utils.binding_utils import MjSim
    from robosuite.utils.camera_utils import get_real_depth_map
    from v164_clean_object_registration import probe
    from v201_clean_foreground_support import masks

    counter=Counter()
    captured={}
    previous=MjSim.render
    geom=int(mjtObj.mjOBJ_GEOM)

    def render(sim,*args,**kwargs):
        camera=kwargs.get("camera_name")
        if kwargs.get("segmentation") and camera in VIEWS:
            frame=probe.STRIDE*counter[camera]
            counter[camera]+=1
            view=VIEWS[camera]
            if view in case["frames"].get(str(frame),[]):
                assert not kwargs.get("depth")
                seg,buffer=previous(sim,*args,**dict(kwargs,depth=True))
                depth=get_real_depth_map(sim,buffer)
                assert np.isfinite(depth).all() and (depth>0).all()
                quantiles,area=metrics(depth,seg[:,:,0]==geom)
                physical=physical_geometry_residual(sim,camera,seg,depth,geom,int(mjtGeom.mjGEOM_PLANE),int(mjtGeom.mjGEOM_BOX))
                captured[frame,view]=(quantiles,area,physical)
                return seg
        return previous(sim,*args,**kwargs)

    with patch.object(MjSim,"render",render):
        result=probe.replay(env,case["replay"],task)
    assert all(counter[c]==len(result["rows"]) for c in VIEWS)
    expected={(int(f),v) for f,views in case["frames"].items() for v in views}
    assert captured.keys()==expected and sha(case["registration"])==case["registration_sha256"]
    old={r["frame"]:r for r in read(case["registration"])["rows"]}
    new={r["frame"]:r for r in result["rows"]}
    rows,depths,hits,rejected=[],[],[],[]
    for frame,view in sorted(captured):
        row=dict(episode=result["episode"],split=result["split"],task=task["task"],frame=frame,view=view)
        if not any(masks.admitted_view(old[frame],new[frame],obj,view) for obj in old[frame]["views"]):
            rejected.append(dict(row,reason="strict_original_rgb_and_pose_registration"))
            continue
        quantiles,area,physical=captured[frame,view]
        rows.append(dict(row,static_world_geometry_check=physical))
        depths.append(quantiles)
        hits.append(area)
    return rows,depths,hits,rejected


def replay(pilot=False):
    assert os.environ.get("SLURM_JOB_ID") and os.environ.get("CUDA_VISIBLE_DEVICES")
    fixed=read(PLAN)
    assert fixed["identity_sha256"]==digest({k:v for k,v in fixed.items() if k!="identity_sha256"})
    assert fixed["only_original_clean"] and all(sha(p)==h for p,h in fixed["source_sha256"].items())
    shard=-1 if pilot else int(os.environ["SLURM_ARRAY_TASK_ID"])
    job=os.environ["SLURM_JOB_ID"]
    out=BASE/(f"PILOT_{job}" if pilot else f"GPU_{job}_s{shard}")
    out.mkdir()
    os.environ["LIBERO_CONFIG_PATH"]=str(ROOT/"phase1/configs/libero")
    sys.path.insert(0,str(VENDOR))
    from bind_egl_cuda import bind_egl_to_current_cuda
    from simulator_logging import prepare_simulator_logging
    from v164_clean_object_registration import probe

    prepare_simulator_logging(out)
    device=bind_egl_to_current_cuda(out/"binding")
    assert "L40S" in device["CUDA_name"]
    from libero.libero.envs import OffScreenRenderEnv

    probe.cv2.setNumThreads(1)
    rows,depths,hits,rejected=[],[],[],[]
    tasks=[dict(task,cases=task["cases"][:1]) for group in fixed["shards"] for task in group if task["task"] in (0,2,9)] if pilot else fixed["shards"][shard]
    for task in tasks:
        env=OffScreenRenderEnv(bddl_file_name=str(VENDOR/"libero/libero/bddl_files/libero_10"/f"{task['bddl']}.bddl"),
                               camera_heights=RAYS,camera_widths=RAYS)
        env.seed(task["settings"]["seed"])
        try:
            for case in task["cases"]:
                try:
                    selected,z,c,missed=capture_case(env,case,task)
                except AssertionError as error:
                    existing=traceback.extract_tb(error.__traceback__)[-1]
                    if existing.name!="replay" or existing.line!="assert len(rows)==len(selected) and env.check_success() and done":
                        raise
                    key={k:case["replay"][k] for k in ("episode","split")}
                    rejected.extend(dict(key,task=task["task"],frame=int(frame),view=view,reason="original_endpoint_not_reproduced")
                                    for frame,views in case["frames"].items() for view in views)
                    print("ORIGINAL_DEPTH_ENDPOINT_REJECTED",task["task"],key["episode"],flush=True)
                    continue
                rows.extend(selected);depths.extend(z);hits.extend(c);rejected.extend(missed)
                print("ORIGINAL_DEPTH",task["task"],case["replay"]["episode"],len(selected),len(missed),flush=True)
        finally:
            env.close()
    path=out/"labels.npz"
    if pilot:
        assert {r["task"] for r in rows}=={0,2,9}
        assert sum(r["static_world_geometry_check"] is not None for r in rows)>=3
    np.savez_compressed(path,depth_quantiles=np.asarray(depths,dtype=np.float32), valid_ray_fraction=np.asarray(hits,dtype=np.float32))
    write(out/"completed.json",dict(utc=now(),job=job,shard=shard,plan=fixed["identity_sha256"],rows=rows,
          rejected=rejected,npz=str(path),sha256=sha(path),image_outputs=0,policy_updates=0,new_scored_rollouts=0,shared_writes=0))


def audit():
    fixed=read(PLAN)
    launch=read(BASE/"submission.json")
    assert launch["plan"]==fixed["identity_sha256"] and all(sha(p)==h for p,h in fixed["source_sha256"].items())
    valid,coverage,evidence=set(),Counter(),{}
    for shard,tasks in enumerate(fixed["shards"]):
        handle=f"{launch['label_array']}_{shard}"
        state=subprocess.check_output(["sacct","-X","-n","-P","-j",handle,"-o","JobID,State,ExitCode"],text=True).strip()
        assert state==f"{handle}|COMPLETED|0:0"
        file,=BASE.glob(f"GPU_*_s{shard}/completed.json")
        receipt=read(file)
        assert receipt["plan"]==launch["plan"] and receipt["shard"]==shard
        assert receipt["image_outputs"]==receipt["policy_updates"]==receipt["new_scored_rollouts"]==receipt["shared_writes"]==0
        assert sha(receipt["npz"])==receipt["sha256"]
        with np.load(receipt["npz"],allow_pickle=False) as f:
            z,c=f["depth_quantiles"],f["valid_ray_fraction"]
        assert z.shape==(len(receipt["rows"]),GRID**2,3) and c.shape==z.shape[:2]
        is_valid=c>=HIT_FRACTION
        assert (c>=0).all() and (c<=1).all() and np.isnan(z[~is_valid]).all()
        assert np.isfinite(z[is_valid]).all() and (z[is_valid]>0).all() and (np.diff(z[is_valid],axis=-1)>=0).all()
        expected={(case["replay"]["episode"],int(frame),view):(case["replay"]["split"],task["task"])
                  for task in tasks for case in task["cases"] for frame,views in case["frames"].items() for view in views}
        actual={row_key(r):(r["split"],r["task"]) for r in receipt["rows"]+receipt["rejected"]}
        assert actual==expected and len(actual)==len(receipt["rows"])+len(receipt["rejected"])
        for row,mask in zip(receipt["rows"],is_valid,strict=True):
            k=row_key(row)
            assert k not in valid
            valid.add(k)
            s=row["split"]
            coverage[f"{s}_views"]+=1
            coverage[f"{s}_task{row['task']}"]+=1
            coverage[f"{s}_valid_tiles"]+=int(mask.sum())
            if row["static_world_geometry_check"] is not None:
                assert row["static_world_geometry_check"]["p95_metres"]<.003
                coverage[f"{s}_geometry_verified_views"]+=1
        coverage["rejected"]+=len(receipt["rejected"])
        evidence[str(file)]=sha(file)
    assert len(valid)+coverage["rejected"]==fixed["selected_views"]
    assert coverage["train_geometry_verified_views"]>0 and coverage["validation_geometry_verified_views"]>0
    write(BASE/"verified.json",dict(utc=now(),only_original_clean=True,plan=launch["plan"],sources=evidence,
                                     valid_views=len(valid),coverage=dict(coverage),new_scored_rollouts=0,policy_updates=0))
    print("ORIGINAL_DEPTH_VERIFIED",dict(coverage),flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("freeze","pilot","replay","audit"))
    {"freeze":freeze,"pilot":lambda:replay(pilot=True),"replay":replay,"audit":audit}[p.parse_args().stage]()
