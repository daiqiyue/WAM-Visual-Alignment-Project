"""Fit a clean-only spatial-feature envelope and measure frozen policy actions."""

from argparse import ArgumentParser
from collections import defaultdict
import os
from pathlib import Path

import numpy as np
import torch

from v33.common import ROOT, allocation, digest, now, sha, write
from v227_clean_metric_geometry.depth import read
from v166_clean_object_motion_readout.probe import slurm_done

from . import spatial


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
NATIVE = BASE.parent / "v365_camera_isolation/plan.json"
GALLERY = BASE.parent / "v259_gallery_attention/plan.json"
ARCHIVE = BASE.parent / "v184_query_free_wrist_policy/development"
PHASE = (.2, .5, .8)
CAP = 1.03


def fixture():
    modes = spatial.basis("cpu")
    torch.testing.assert_close(modes.T @ modes, torch.eye(len(spatial.MODES)), rtol=0, atol=2e-6)
    torch.testing.assert_close(modes.sum(0), torch.zeros(len(spatial.MODES)), rtol=0, atol=2e-6)
    memory = [torch.zeros((1,784,2048), dtype=torch.bfloat16) for _ in range(8)]
    positions = spatial.POSITIONS[1]
    memory[2][0, positions] = (modes[:, :1] * 20).expand(-1,2048).to(torch.bfloat16)
    c = spatial.project(memory,modes)
    center, scale = torch.zeros_like(c), torch.ones_like(c)
    inactive, n = spatial.bounded(memory,modes,(center,scale,torch.full((8,2),10.)))
    assert inactive is memory and n == 0
    limit = torch.ones((8,2))
    edited, n = spatial.bounded(memory,modes,(center,scale,limit))
    assert n == 1 and all(torch.equal(a[:,392:],b[:,392:]) for a,b in zip(memory,edited,strict=True))
    assert torch.equal(memory[2][:,spatial.POSITIONS[0]],edited[2][:,spatial.POSITIONS[0]])
    assert abs(float(spatial.project(edited,modes)[2,1,0,0]) - len(spatial.MODES)**.5) < .02
    assert float(spatial.project(memory,modes)[2,1,0,0]) > 19.


def freeze():
    assert not PLAN.exists()
    torch.set_num_threads(1)
    fixture()
    split_file=ROOT/"dataset_split_v3.json"
    split=read(split_file)
    anchor=read(NATIVE)
    frames=defaultdict(list)
    for item in split["episodes"]:
        if item["split"]=="train" and item["length"]>=9:
            frames[item["task_index"]].append(item)
    groups={}
    for task, items in sorted(frames.items()):
        ordered=sorted(items,key=lambda r:digest(["envelope",r["task_index"],r["episode_index"]]))
        assert len(ordered)>=20 and len({r["instruction"] for r in ordered})==1
        n_calibration=max(5,len(ordered)//4)
        groups[str(task)]=dict(instruction=ordered[0]["instruction"],episodes=[
            dict(episode=r["episode_index"], role="calibrate" if i<n_calibration else "fit",
                 frames=[int((r["length"]-1)*q) for q in PHASE])
            for i,r in enumerate(ordered)])
    assert len(groups)==10 and sum(len(x["episodes"]) for x in groups.values())==308
    held=[r for r in split["episodes"] if r["split"]=="validation" and r["length"]>=9]
    assert len(held)==71 and len(anchor["validation"])==142
    assert not {r["episode"] for x in groups.values() for r in x["episodes"]}&{r["episode_index"] for r in held}
    shards=sorted(ARCHIVE.glob("verified_shard*.json"))
    cases=[r for f in shards for r in read(f)["rows"]]
    clean=[r for r in cases if r["suite"]=="clean"]
    background=[r for r in cases if r["category"]=="Background Textures"]
    assert len(clean)==20 and len(background)==40
    files=[Path(__file__),Path(spatial.__file__),BASE/"GPU.sbatch",BASE/"AUDIT.sbatch",
           split_file,NATIVE,GALLERY,*shards]
    p=dict(utc=now(),checkpoint=anchor["checkpoint"],groups=groups,
           validation=anchor["validation"],clean=clean,background=background,
           fit_only_original_clean=True,mode_yx=spatial.MODES,optimizer_updates=0,new_rollouts=0,
           clean_maximum_action_mae_ratio=CAP, sources={str(f):sha(f) for f in files})
    p["identity_sha256"]=digest(p)
    write(PLAN,p)
    print("LOCKED_ORIGINAL_CLEAN_FEATURE_ENVELOPE",len(groups),len(held),flush=True)


def checked():
    p=read(PLAN)
    assert digest({k:v for k,v in p.items() if k!="identity_sha256"})==p["identity_sha256"]
    assert all(sha(f)==h for f,h in p["sources"].items())
    assert p["fit_only_original_clean"] and p["optimizer_updates"]==p["new_rollouts"]==0
    return p


def fit(rt, plan, modes, artifact):
    from v6.data import Windows
    from v273_wrist_region_action_causality import diagnose as native

    training=Windows("train")
    bank, coverage={},{}
    for task, group in plan["groups"].items():
        coefficients=defaultdict(list)
        for r in group["episodes"]:
            values=[]
            for frame in r["frames"]:
                item=training.at(dict(episode_index=r["episode"],frame=frame,split="train",task_index=int(task)))
                assert item["split"]=="train" and item["current"].instruction==group["instruction"]
                seed=375000+r["episode"]*4096+frame
                values.append(spatial.project(native.memory(rt,item["current"],seed),modes))
            coefficients[r["role"]].append(torch.stack(values))
        train=torch.cat(coefficients["fit"],dim=0)
        calibration=torch.stack(coefficients["calibrate"])
        bank[group["instruction"]]=spatial.estimate(train,calibration)
        coverage[task]={role:len(v) for role,v in coefficients.items()}
        print("ORIGINAL_CLEAN_ENVELOPE_TASK",task,coverage[task],flush=True)
    arrays=np.stack([[x.detach().cpu().numpy() for x in value[:2]] for value in bank.values()])
    limits=np.stack([value[2].cpu().numpy() for value in bank.values()])
    np.savez_compressed(artifact, instructions=list(bank),limits=limits,centres=arrays[:,0],scales=arrays[:,1])
    return bank, coverage


@torch.no_grad()
def run():
    from v6.data import Windows
    from v218_proprio_memory_projection.screen import losses
    from v259_gallery_attention import probe as gallery
    from v273_wrist_region_action_causality import diagnose as native
    from v316_frozen_fixture_probe_integrity.run import FrozenCheckpointFingerprint
    from v369_local_background_memory.probe import archived

    node=allocation()
    assert "H100" in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    plan,spec=checked(),gallery.checked()
    out=BASE/f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    rt=native.restored(out,plan,spec["source_checkpoint"],spec)
    fingerprint=FrozenCheckpointFingerprint()
    initial=fingerprint(rt.model)
    assert initial==spec["source_checkpoint"]["fingerprint"]
    rt.model.eval().requires_grad_(False)
    modes=spatial.basis("cuda")
    artifact=out/"fitted_envelope.npz"
    bank,coverage=fit(rt,plan,modes,artifact)
    artifact_hash=sha(artifact)
    write(out/"fit_completed.json",dict(utc=now(),plan=plan["identity_sha256"],coverage=coverage,
        artifact=str(artifact),sha256=artifact_hash,plus_inputs=0,optimizer_updates=0))

    def measure(obs,seed):
        original=native.memory(rt,obs,seed)
        corrected,n=spatial.bounded(original,modes,bank[obs.instruction])
        raw=native.action(rt,obs,seed,original)
        adjusted=raw if not n else native.action(rt,obs,seed,corrected)
        return raw,adjusted,n

    validation=Windows("validation")
    rows=[]
    for i in plan["validation"]:
        item=validation.get(i)
        assert item["split"]=="validation"
        raw,result,n=measure(item["current"],168000+i)
        rows.append(dict(index=i,episode=item["episode_index"],edited_layer_views=n,base=losses(rt,raw,item),
                         adjusted=losses(rt,result,item),changed_actions=not np.array_equal(raw,result)))
    clean=out/"clean.json"
    write(clean,dict(rows=rows,plan=plan["identity_sha256"]))
    diagnostic,references=[],{}
    for r in plan["clean"]:
        current,expected,state=archived(r)
        raw,adjusted,_=measure(current,r["policy_seed"])
        np.testing.assert_array_equal(raw,expected)
        references[r["task_index"],r["init_state_id"]]=expected,state
    for r in plan["background"]:
        current,expected,state=archived(r)
        clean_action,clean_state=references[r["task_index"],r["init_state_id"]]
        np.testing.assert_array_equal(state,clean_state)
        raw,adjusted,n=measure(current,r["policy_seed"])
        np.testing.assert_array_equal(raw,expected)
        errors=[float(np.mean((a[:4,:3]-clean_action[:4,:3])**2)**.5) for a in (raw,adjusted)]
        diagnostic.append(dict(case=r["case_id"],task=r["task_index"],errors=errors,edited_layer_views=n))
    assert fingerprint(rt.model)==initial and sha(artifact)==artifact_hash
    write(out/"completed.json",dict(utc=now(),node=node["NodeList"],plan=plan["identity_sha256"],
          fit_artifact_sha256=artifact_hash,clean_sha256=sha(clean),diagnostic=diagnostic,
          frozen_checkpoint_verified=True,sixty_archived_native_actions_exact=True,optimizer_updates=0,new_rollouts=0))


def audit(job):
    slurm_done(job)
    p=checked()
    root=BASE/f"GPU_{job}"
    final,clean,fit_report=[read(root/k) for k in ("completed.json","clean.json","fit_completed.json")]
    assert all(r["plan"]==p["identity_sha256"] for r in (final,clean,fit_report))
    assert sha(root/"clean.json")==final["clean_sha256"]
    assert sha(fit_report["artifact"])==fit_report["sha256"]==final["fit_artifact_sha256"]
    assert final["frozen_checkpoint_verified"] and final["sixty_archived_native_actions_exact"]
    assert final["optimizer_updates"]==final["new_rollouts"]==fit_report["plus_inputs"]==0
    assert [r["index"] for r in clean["rows"]]==p["validation"]
    grouped=defaultdict(list)
    for r in clean["rows"]:
        grouped[r["episode"]].append([r["base"],r["adjusted"]])
    matrix=np.array([np.mean(rows,axis=0) for rows in grouped.values()])
    assert matrix.shape==(71,2,2)
    raw,adjusted=matrix.mean(0)
    ratios=adjusted/raw
    diagnostic=final["diagnostic"]
    assert [x["case"] for x in diagnostic]==[x["case_id"] for x in p["background"]]
    bg=np.array([r["errors"] for r in diagnostic])
    result=dict(utc=now(),job=job,plan=p["identity_sha256"],qualifies_clean_screen=bool((ratios<=CAP).all()),
                clean_mae_ratios=ratios.tolist(),clean_actions_changed=sum(r["changed_actions"] for r in clean["rows"]),
                clean_modified_windows=sum(r["edited_layer_views"]>0 for r in clean["rows"]),
                archive_background_median_xyz_rms=np.median(bg,axis=0).tolist(),
                archive_background_edited=sum(r["edited_layer_views"]>0 for r in diagnostic),
                archive_background_actions_closer=sum(bool(b<a) for a,b in bg), archive_background=diagnostic,
                optimizer_updates=0,new_rollouts=0,source_sha256=sha(root/"completed.json"))
    write(BASE/"verified.json",result)
    print({k:v for k,v in result.items() if k!="archive_background"},flush=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","run","audit"))
    parser.add_argument("job",nargs="?")
    args=parser.parse_args()
    if args.stage=="audit":
        audit(args.job)
    else:
        {"freeze":freeze,"run":run}[args.stage]()
