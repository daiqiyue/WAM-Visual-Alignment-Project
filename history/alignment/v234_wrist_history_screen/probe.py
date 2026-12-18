"""Measure pose-warped historical wrist memories through the original action reader."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import os

import numpy as np

from v33.common import ROOT,digest,now,sha,write
from v227_clean_metric_geometry.depth import read
from v230_gravity_height_readout import screen as camera
from v233_wrist_geometry_transport import check as physical


BASE = Path(__file__).resolve().parent
PLAN = BASE/"plan.json"
CONTROL = ROOT/"alignment/v216_contact_direct/production"
INITIAL = CONTROL/"GPU_7214347_matched_native"/"initial.json"
PRIOR = ROOT/"alignment/v224_pose_surface_prior"
AGE = 8
ALPHA = .5


def pose(current,rig):
    centre,rotation = camera.camera(np.asarray(current.proprio),rig)
    return dict(origin=centre,rotation=rotation,world_rays=camera.rays(rig["fovy"])@rotation.T,fovy=rig["fovy"])


def indices(previous,current,prior,rig,z):
    dst = prior.cells(current.proprio,current.instruction)
    old = prior.cells(previous.proprio,previous.instruction)
    assert len(set(dst))==len(dst) and len(set(old))==len(old)
    if not len(dst) or not len(old):
        return dst[:0],dst[:0]
    source,visible,_ = physical.previous_tiles(pose(current,rig),pose(previous,rig),dst,z)
    choose = visible & np.isin(source,old) & np.isin(dst,old)
    return dst[choose],source[choose]


def address(tile):
    return (tile//14)*28+14+(tile%14)


def blended(memories,previous,dst,src):
    import torch

    assert len(memories)==8 and previous.shape==memories[0].shape==(1,784,2048)
    current = memories[0]
    saved = current.clone()
    dest = torch.as_tensor(address(dst),device=current.device)
    source = torch.as_tensor(address(src),device=current.device)
    a,b = (t.float() for t in (current[0,dest],previous[0,source]))
    ratio = (a.square().mean(-1,keepdim=True).sqrt()/b.square().mean(-1,keepdim=True).sqrt().clamp_min(1e-6)).clamp(.5,2.)
    saved[0,dest] = torch.lerp(a,b*ratio,ALPHA).to(current.dtype)
    keep = torch.ones(784,device=current.device,dtype=torch.bool)
    keep[dest] = False
    assert torch.equal(saved[:,keep],current[:,keep])
    return [saved,*memories[1:]]


def tests():
    import torch

    physical.preflight()
    source = torch.randn((1,784,2048),generator=torch.Generator().manual_seed(234))
    stationary = blended([source]*8,source,np.array([7,8]),np.array([7,8]))
    assert all(torch.equal(t,source) for t in stationary)
    past = torch.flip(source,[1])
    n = blended([source]*8,past,np.array([7,8]),np.array([8,9]))
    assert (n[0]!=source).any(-1).nonzero()[:,1].tolist()==[21,22]
    assert all(t is source for t in n[1:])


def freeze():
    from v166_clean_object_motion_readout.probe import slurm_done

    tests()
    assert not PLAN.exists() and not os.environ.get("CUDA_VISIBLE_DEVICES")
    sub = read(physical.BASE/"submission.json")
    slurm_done(sub["job"])
    verified = physical.BASE/"verified.json"
    result = read(verified)
    assert result["plan"]==read(physical.BASE/"plan.json")["identity_sha256"]
    assert result["original_clean_only"] and result["policy_updates"]==result["new_rollouts"]==0
    assert result["heldout_stats"][str(AGE)]["paired_improvement_95_m"][0]>0
    match = read(CONTROL/"plan.json")
    fitted = read(PRIOR/"submission.json")
    fit = PRIOR/f"CPU_{fitted['job']}"/"completed.json"
    packed = read(fit)
    assert packed["original_clean_only"] and sha(packed["pose_bank"])==packed["pose_bank_sha256"]
    source=(Path(__file__),BASE/"PROBE_GPU.sbatch",verified,physical.BASE/"plan.json",Path(physical.__file__),
            Path(camera.__file__),camera.CALIBRATION,camera.DATASET,CONTROL/"plan.json",INITIAL,
            PRIOR/"submission.json",PRIOR/"policy.py",PRIOR/"fit.py",fit)
    record=dict(utc=now(),original_clean_only=True,readers="first action cross-attention only",
                 ages=[AGE],alpha=ALPHA,selection="current and both historical source cells pass the same pose-only clean prior",
                 fixed_action_validation=match["validation_indices"],native_checkpoint=match["parent_10k"],
                 native_source_sha256={str(p):sha(p) for p in source},scored_rollouts=0,policy_updates=0)
    record["identity_sha256"]=digest(record)
    write(PLAN,record)
    print("CLEAN_WRIST_HISTORY_PLAN",len(record["fixed_action_validation"]),record["identity_sha256"],flush=True)


def comparison(rows):
    scopes={}
    for label,subset in (("all",rows),("intervened",[r for r in rows if r["cells"]])):
        values=defaultdict(lambda:defaultdict(list))
        for r in subset:
            for k in ("native","same_index","transported"):
                values[k][r["episode"]].append(r["scores"][k])
        measures={k:np.asarray([np.mean(v,axis=0) for v in each.values()]) for k,each in values.items()}
        scores={k:v.mean(axis=0).tolist() for k,v in measures.items()}
        bands={}
        for arm in ("same_index","transported"):
            if arm not in measures:
                continue
            delta=measures[arm]-measures["native"]
            sample=np.random.default_rng(234).integers(0,len(delta),(10000,len(delta)))
            bands[arm]=np.quantile(delta[sample].mean(1),[.025,.975],axis=0).tolist()
        scopes[label]=dict(windows=len(subset),scores_full_and_first_four=scores,episode_delta_95=bands)
    return scopes


def run():
    import torch
    from v6.checkpoint import rng
    from v6.data import Windows
    from v34.verify_training import same_values
    from v67_arps.utils import fingerprint
    from v92_checkpoint_io.checkpoint import load
    from v124_future_noise_medoid import screen as native
    from v217_visual_proprio_reliability import probe as anchor
    from v218_proprio_memory_projection.screen import action_pair,allocation,losses
    from v224_pose_surface_prior.policy import prior_from_receipt

    plan=read(PLAN)
    assert plan["identity_sha256"]==digest({k:v for k,v in plan.items() if k!="identity_sha256"})
    assert plan["original_clean_only"] and all(sha(p)==h for p,h in plan["native_source_sha256"].items())
    assert plan["ages"]==[AGE] and plan["alpha"]==ALPHA
    device=allocation(torch)
    assert "H100" in device["model"]
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    job=os.environ["SLURM_JOB_ID"]
    out=BASE/f"GPU_{job}"
    out.mkdir()
    runtime=native.restore(out/"runtime",native.checked())
    foundation=anchor.checked()
    point=foundation["checkpoint"]
    assert point["receipt"]["sha256"]==plan["native_checkpoint"]
    assert load(point["receipt"],runtime,read(foundation["anchor_plan"]))["step"]==10000
    expected=fingerprint(runtime.model)
    assert expected==point["fingerprint"] and runtime.teacher is None
    runtime.model.eval()
    held=Windows("validation")
    prior,_=prior_from_receipt()
    calibr=read(camera.CALIBRATION)["camera_calibration"]
    planes=read(physical.BASE/"verified.json")["training_plane_medians"]
    reference=read(INITIAL)["action_windows"]
    rows=[]
    changed=0

    def memory(observation,seed):
        hid,meta=runtime.action_conditioning_pass(observation,seed)
        assert not meta["GT_future_in_condition"] and meta["camera_order"]==["external","wrist"]
        return runtime.memories(hid,observation)

    with torch.no_grad():
        for index,ref in zip(plan["fixed_action_validation"],reference,strict=True):
            w=held.spec(index)
            item=held.at(w)
            current=item["current"]
            seed=168000+index
            current_mem=memory(current,seed)
            global_random=rng()
            base=action_pair(runtime,item,seed,current_mem)
            score=losses(runtime,base,item)
            assert dict(key=item["key"],mae=score[0],first_four=score[1])==ref
            assert same_values(global_random,rng())
            scores={k:score for k in ("native","same_index","transported")}
            status={k:False for k in ("same_index","transported")}
            cells,moved=0,0
            if w["frame"]>=AGE:
                prev=held.at(dict(w,frame=w["frame"]-AGE))["current"]
                assert prev.instruction==current.instruction
                rig=calibr[current.instruction]["geometry"]["wrist"]
                dst,src=indices(prev,current,prior,rig,planes[str(w["task_index"])]["world_z"])
                if len(dst)>=2:
                    old=memory(prev,seed-1)[0]
                    cells,moved=len(dst),int(np.count_nonzero(dst!=src))
                    global_random=rng()
                    for k,origin in (("same_index",dst),("transported",src)):
                        reading=blended(current_mem,old,dst,origin)
                        result=action_pair(runtime,item,seed,reading)
                        assert same_values(global_random,rng())
                        status[k]=not np.array_equal(base,result)
                        scores[k]=losses(runtime,result,item)
                    assert np.array_equal(action_pair(runtime,item,seed,current_mem),base)
            changed+=int(status["transported"])
            rows.append(dict(key=item["key"],episode=w["episode_index"],task=w["task_index"],cells=cells,moved_cells=moved,
                             scores=scores,changed=status))
    assert fingerprint(runtime.model)==expected and len(rows)==142
    write(out/"completed.json",dict(utc=now(),job=job,plan=plan["identity_sha256"],device=device,original_clean_only=True,
         action_checkpoint_unchanged=True,native_action_windows_exact=142,auxiliary_rows_changed=changed,
         weights_modified=False,new_policy_updates=0,scored_rollouts=0,shared_writes=0,
         stats=comparison(rows),rows=rows))
    print("CLEAN_WRIST_HISTORY",changed,comparison(rows),flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("freeze","probe"))
    {"freeze":freeze,"probe":run}[p.parse_args().stage]()
