"""Measure calibrated/raw action sensitivity at already archived paired initial states."""

from argparse import ArgumentParser
from pathlib import Path
import os

import numpy as np

from v33.common import allocation,digest,now,sha,write
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v326_native_wrist_checkpoint_mix import mix
from v327_calibrated_wrist_memory import calibration


BASE=Path(__file__).resolve().parent
PLAN=BASE/"plan.json"
ARMS=("anchor","raw","calibrated")
FAMILIES=("Light Conditions","Background Textures","Sensor Noise")


def freeze():
    m=mix.checked(); cal=calibration.checked(); verified=calibration.BASE/"verified.json"
    proposal=read(verified); assert proposal["plan"]==cal["identity_sha256"] and proposal["no_plus_read"]
    mode=proposal["selected"]; assert mode and proposal["scores"][mode.replace("aligned","raw")]["passes_clean"]
    alpha=float(mode.rsplit("_",1)[1])
    anchor=mix.ANCHOR/"summary.json"; report=read(anchor)
    rows={r["case_id"]:r for r in report["rows"] if r["arm"]=="query_free_wrist_alignment"}
    assert len(rows)==140 and all(r["checkpoint_sha256"]==m["native"]["receipt"]["sha256"] for r in rows.values())
    dataset={}; files={Path(__file__),BASE/"GPU.sbatch",BASE/"CPU.sbatch",anchor,verified,calibration.PLAN,mix.PLAN}
    for case,r in rows.items():
        metadata=Path(r["metadata"]); root=metadata.parent
        assert sha(metadata)==r["metadata_sha256"]
        guard=root/"canonical_start_guard.json"; info=read(guard); assert info["passed"]
        rgb=root/"first_current_before_guard.npz"; commands=root/"actions.npy"
        assert sha(commands)==r["executed_action_array_sha256"]
        artifact=[rgb,commands,guard]
        files.update((metadata,*artifact))
        actual=info["actual"]
        dataset[case]=dict(case_id=case,receipt=r,observation=str(rgb),actions=str(commands),guard=actual)
    pairs={}
    for k,r in rows.items():
        if r["suite"]!="plus":
            continue
        p=f"clean_t{r['task_index']:02d}_i{r['init_state_id']:02d}"
        assert p in rows and rows[p]["policy_seed"]==r["policy_seed"]
        assert all(dataset[p]["guard"][field]==dataset[k]["guard"][field] for field in
                   ("proprio_sha256","instruction","post_warmup_simulator_state_sha256"))
        assert any(dataset[p]["guard"][k1]!=dataset[k]["guard"][k1] for k1 in ("image_sha256","wrist_sha256"))
        pairs[k]=p
    assert len(pairs)==120 and all(sum(rows[k]["category"]==name for k in pairs)==40 for name in FAMILIES)
    fit=proposal["artifact"]; assert sha(fit["path"])==fit["sha256"]
    files.add(Path(fit["path"]))
    record=dict(utc=now(),alpha=alpha,fit=fit,records=dataset,pairs=pairs,policy_updates=0,
                new_rollouts=0,no_ood_fit=True,source_calibration=cal["identity_sha256"],
                metric="within-policy first-four XYZ change vs exact clean start, same state and seeds; report distance to original anchor clean separately",
                sources={str(f):sha(f) for f in files})
    record["identity_sha256"]=digest(record); assert not PLAN.exists();write(PLAN,record)


def checked():
    p=read(PLAN); assert p["identity_sha256"]==digest({k:v for k,v in p.items() if k!="identity_sha256"})
    assert all(sha(f)==h for f,h in p["sources"].items());return p


def run():
    import torch
    from v33.evaluate import array_hash
    from v259_gallery_attention import probe
    from wrappers.models import CurrentObservation

    allocation(); assert "H100" in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    p=checked(); m=mix.checked()
    out=BASE/f"GPU_{os.environ['SLURM_JOB_ID']}";out.mkdir()
    rt=mix.native.restored(out,{"checkpoint":m["native"]["receipt"]["sha256"]},m["native"],probe.checked())
    with np.load(p["fit"]["path"],allow_pickle=False) as z:
        fit={k:torch.as_tensor(z[k],device="cuda") for k in z.files}
    ix=torch.as_tensor(mix.WRIST["current_wrist"].copy(),device="cuda")
    results={}
    with torch.no_grad():
        model=mix.PairedMemory(rt,m)
        for key,record in p["records"].items():
            with np.load(record["observation"],allow_pickle=False) as z:
                inp=CurrentObservation(z["image"],z["wrist_image"],z["proprio"],str(z["instruction"].item()))
            g=record["guard"]
            assert [array_hash(a) for a in (inp.image,inp.wrist_image,inp.proprio)]==[g[k] for k in ("image_sha256","wrist_sha256","proprio_sha256")]
            assert inp.instruction==g["instruction"]
            seed=record["receipt"]["policy_seed"]
            ref,donor=calibration.read_both(model,inp,seed)
            a,d=calibration.selected(ref,ix),calibration.selected(donor,ix)
            anchor=mix.native.action(rt,inp,seed,ref)
            old=np.load(record["actions"],allow_pickle=False)[:8].copy();old[:,6]=old[:,6]<0
            np.testing.assert_array_equal(old,anchor)
            result={"anchor":anchor.tolist()}
            for mode,source in (("raw",d),("calibrated",calibration.align(d,fit))):
                memories=calibration.replace(ref,torch.lerp(a,source,p["alpha"]),ix)
                result[mode]=mix.native.action(rt,inp,seed,memories).tolist()
            results[key]=result
            if len(results)%20==0:
                print("ARCHIVED_PAIRS_ACTIONS",len(results),flush=True)
        assert model.mode=="anchor" and model.fingerprint(rt.model)==model.native_digest
    assert len(results)==140
    write(out/"completed.json",dict(plan=p["identity_sha256"],rows=results,no_new_rollouts=True,policy_updates=0,all_anchor_exact=True))


def compare(rows,group):
    def ordered(arm,measure):return np.asarray([r[arm][measure] for r in rows])

    tags=sorted({r["task"] for r in rows});task=np.array([r["task"] for r in rows]);table={}
    picks=np.random.default_rng(329).integers(0,len(tags),(10000,len(tags)))
    for measure in ("own_xyz","anchor_clean_xyz","own_rotation"):
        results={a:ordered(a,measure) for a in ARMS}
        contrasts={}
        for other in ("anchor","raw"):
            d=results["calibrated"]-results[other]
            bytask=np.array([d[task==t].mean() for t in tags])
            contrasts[other]=dict(mean_delta=float(d.mean()),wins=int((d<0).sum()),
                                   task_interval=np.quantile(bytask[picks].mean(1),[.025,.975]).tolist())
        table[measure]=dict(mean={a:float(v.mean()) for a,v in results.items()},
                           median={a:float(np.median(v)) for a,v in results.items()},calibrated_against=contrasts)
    return dict(group=group,cases=len(rows),metrics=table)


def audit(job):
    slurm_done(job); p=checked(); src=BASE/f"GPU_{job}/completed.json"; raw=read(src)
    assert raw["plan"]==p["identity_sha256"] and raw["all_anchor_exact"] and raw["no_new_rollouts"] and raw["policy_updates"]==0
    assert set(raw["rows"])==set(p["records"])
    rows=[]
    for k,clean in p["pairs"].items():
        a,b=(raw["rows"][i] for i in (clean,k)); rec=p["records"][k]["receipt"]
        r=dict(case=k,clean=clean,category=rec["category"],task=rec["task_index"])
        anchor=np.asarray(a["anchor"],dtype=float);assert anchor.shape==(8,7)
        for arm in ARMS:
            source,target=[np.asarray(v[arm],dtype=float) for v in (a,b)]
            assert source.shape==target.shape==(8,7) and np.isfinite(source).all() and np.isfinite(target).all()
            own=target-source
            r[arm]=dict(own_xyz=float(np.sqrt(np.mean(own[:4,:3]**2))),
                own_rotation=float(np.sqrt(np.mean(own[:4,3:6]**2))),
                anchor_clean_xyz=float(np.sqrt(np.mean((target[:4,:3]-anchor[:4,:3])**2))),
                gripper_differences=int((own[:,6]!=0).sum()))
        rows.append(r)
    results={k:compare([r for r in rows if k=="All" or r["category"]==k],k) for k in ("All",*FAMILIES)}
    out=BASE/"verified.json"; assert not out.exists()
    write(out,dict(utc=now(),source_sha256=sha(src),plan=p["identity_sha256"],new_rollouts=0,policy_updates=0,results=results,rows=rows))
    print(results,flush=True)


if __name__=="__main__":
    q=ArgumentParser(description=__doc__);q.add_argument("stage",choices=("freeze","run","audit"));q.add_argument("args",nargs="*")
    a=q.parse_args();{"freeze":freeze,"run":run,"audit":audit}[a.stage](*a.args)
