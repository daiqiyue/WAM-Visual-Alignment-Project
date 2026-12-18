"""Separate coarse-detail limits from direction errors on identical states."""

from argparse import ArgumentParser
from collections import defaultdict
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from v33.common import digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v374_second_object_background import replay as old
from v375_current_spatial_envelope import fit_and_screen as fit, spatial


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
ARCHIVE = old.BASE/"GPU_7239271/completed.json"
SNAPSHOTS = old.BASE/"CPU_7239270/completed.json"
FIT_RUN = fit.BASE/"GPU_7239471/fit_completed.json"
MODES = ("constant", "coarse", "detail", "coarse_matched", "detail_matched", "all_current", "actual_envelope")


def packed(memory, indices):
    return torch.stack([x[0].index_select(0,indices) for x in memory]).float().reshape(8,2,196,2048)


def rms(value):
    return value.square().mean().sqrt()


def split(delta, basis):
    constant=delta.mean(dim=-2,keepdim=True).expand_as(delta)
    centred=delta-constant
    coarse=basis @ (basis.T @ centred)
    detail=centred-coarse
    energy=torch.stack([x.square().mean() for x in (constant,coarse,detail)])
    total=delta.square().mean()
    torch.testing.assert_close(energy.sum(),total,atol=1e-5,rtol=3e-5)
    return constant,coarse,detail,energy


def with_current(memory, values, indices):
    return [base.clone().index_copy_(1,indices,x.reshape(1,392,2048).to(base.dtype))
            for base,x in zip(memory,values,strict=True)]


def fixture():
    basis=spatial.basis("cpu")
    torch.set_num_threads(1)
    g=torch.Generator().manual_seed(376)
    x=torch.randn((8,2,196,16),generator=g)
    constant,coarse,detail,_=split(x,basis)
    torch.testing.assert_close(constant+coarse+detail,x,atol=1e-6,rtol=0)
    torch.testing.assert_close(basis.T@detail,torch.zeros_like(basis.T@detail),atol=5e-6,rtol=0)
    target=torch.zeros((8,2,196,2048),dtype=torch.float32)
    target[0,1,13].fill_(12.)
    actual=[torch.ones((1,784,2048),dtype=torch.bfloat16) for _ in range(8)]
    indices=spatial.POSITIONS.reshape(-1)
    y=with_current(actual,target,indices)
    assert all(torch.equal(m[:,392:],a[:,392:]) for a,m in zip(actual,y,strict=True))
    assert torch.equal(packed(y,indices),target)
    assert torch.all(actual[0]==1.)


def freeze():
    assert not PLAN.exists()
    fixture()
    source=old.checked()
    old_audit=read(old.BASE/"verified.json")
    previous=read(ARCHIVE)
    snapshot=read(SNAPSHOTS)
    fitted=read(FIT_RUN)
    assert old_audit["plan"]==source["identity_sha256"]==previous["plan"]==snapshot["plan"]
    assert sha(ARCHIVE)==old_audit["source_sha256"] and previous["models_frozen"]
    assert len(previous["rows"])==24 and len(source["episodes"])==12
    assert fitted["plan"]==fit.checked()["identity_sha256"] and fitted["plus_inputs"]==0
    assert sha(fitted["artifact"])==fitted["sha256"]
    files=(Path(__file__),BASE/"GPU.sbatch",BASE/"CPU.sbatch",old.PLAN,Path(old.__file__),
           ARCHIVE,SNAPSHOTS,old.BASE/"verified.json",FIT_RUN,Path(fitted["artifact"]),fit.PLAN,fit.BASE/"verified.json",
           Path(spatial.__file__),*map(Path,previous["sources"]))
    p=dict(utc=now(),checkpoint=source["checkpoint"], uses_exposed_development_only=True,
           weight_updates=0,new_scored_rollouts=0, coarse_modes=spatial.MODES,
           conditions=MODES,stage_cases=source["matched_pairs"],
           start_cases=[r["case_id"] for r in fit.checked()["background"]],
           sources={str(f):sha(f) for f in files})
    p["identity_sha256"]=digest(p)
    write(PLAN,p)


def checked():
    p=read(PLAN)
    assert p["identity_sha256"]==digest({k:v for k,v in p.items() if k!="identity_sha256"})
    assert all(sha(f)==h for f,h in p["sources"].items())
    return p


def render(suite,scratch):
    checked()
    p=old.checked()
    proof=read(SNAPSHOTS)
    slurm_done(proof["job"])
    assert proof["plan"]==p["identity_sha256"] and sha(proof["snapshot_file"])==proof["snapshot_sha256"]
    probe=old.old.starts.checked()
    with (patch.multiple(old.old,BASE=BASE,inputs=lambda _: (p,p,probe,proof)),
          patch.object(old.snapshots,"LEADS",old.PHASES)):
        old.old.render(proof["job"],suite,scratch)


def stats_bank(device):
    info=read(FIT_RUN)
    assert sha(info["artifact"])==info["sha256"]
    with np.load(info["artifact"],allow_pickle=False) as bank:
        fields=(bank["centres"],bank["scales"],bank["limits"])
        return {name:tuple(torch.as_tensor(x,device=device) for x in row)
                for name,row in zip(bank["instructions"],zip(*fields,strict=True),strict=True)}


def measurements(rt, baseline_memory, shifted_memory, current, seed, reference, baseline, bank, basis):
    from v273_wrist_region_action_causality import diagnose as native

    indices=spatial.POSITIONS.to(basis.device).reshape(-1)
    original=packed(shifted_memory,indices)
    goal=packed(baseline_memory,indices)
    constant,coarse,detail,energy=split(goal-original,basis)
    coarse_rms,detail_rms=[rms(x) for x in (coarse,detail)]
    common=torch.minimum(coarse_rms,detail_rms)
    choices=dict(constant=constant,coarse=coarse,detail=detail,
                 coarse_matched=coarse*(common/coarse_rms.clamp_min(1e-8)),
                 detail_matched=detail*(common/detail_rms.clamp_min(1e-8)))
    err=lambda a: float(np.mean((np.asarray(a,dtype=np.float64)[:4,:3]-reference[:4,:3])**2)**.5)
    errors={"background":err(baseline)}
    realised={}
    for mode,update in choices.items():
        alt=with_current(shifted_memory,original+update,indices)
        errors[mode]=err(native.action(rt,current,seed,alt))
        if mode.endswith("_matched"):
            realised[mode]=float(rms(packed(alt,indices)-original))
    errors["all_current"]=err(native.action(rt,current,seed,with_current(shifted_memory,goal,indices)))
    transformed,count=spatial.bounded(shifted_memory,basis,bank[current.instruction])
    errors["actual_envelope"]=err(native.action(rt,current,seed,transformed)) if count else errors["background"]
    applied=basis @ (basis.T @ (packed(transformed,indices)-original))
    a, b=float(rms(applied)),float(coarse_rms)
    cosine=float((applied*coarse).mean())/(a*b) if a and b else None
    residual=float(rms(applied-coarse))
    return dict(errors=errors,oracle_energy_fraction=(energy/energy.sum()).tolist(),
                matched_realized_rms=realised,applied_layer_views=count,applied_cosine_to_clean_coarse=cosine,
                coarse_rms_before=b,coarse_rms_after_envelope=residual)


def staged(rt,tmp,bank,basis):
    from v273_wrist_region_action_causality import diagnose as native
    from wrappers.models import CurrentObservation

    p=old.checked()
    out=BASE/f"GPU_{os.environ['SLURM_JOB_ID']}"
    source=read(ARCHIVE)
    probes=old.old.starts.checked()["cases"]
    previous={r["case"]:r for r in source["rows"]}
    # The prior render is immutable and from the same explicitly qualified node.
    for path,expected in source["sources"].items():
        assert sha(out/Path(path).parent.name/Path(path).name)==expected
    cache, rows={},[]
    for case,parent in p["matched_pairs"].items():
        ep=p["episodes"][parent]
        ins=probes[case]["actual"]["instruction"]
        assert ins==probes[parent]["actual"]["instruction"]
        with (np.load(Path(tmp)/f"{parent}.npz",allow_pickle=False) as a,
              np.load(Path(tmp)/f"{case}.npz",allow_pickle=False) as b):
            for label in old.PHASES:
                old_plan=previous[case]["phases"][label]
                seed=old_plan["seed"]
                ca,cb=[read(out/suite/f"{z}.json")["frames"][label] for suite,z in (("clean",parent),("plus",case))]
                old.geometry.check_arrays(a,label,ca)
                old.geometry.check_arrays(b,label,cb)
                assert ca["exact_physics_hash"]==cb["exact_physics_hash"]==old_plan["physics"]
                left,right=(CurrentObservation(*(z[f"{label}_{k}"] for k in ("image","wrist","pose")),ins)
                            for z in (a,b))
                key=(parent,label)
                baseline=np.asarray(old_plan["plans"]["clean"])
                raw=np.asarray(old_plan["plans"]["background"])
                if key not in cache:
                    m=native.memory(rt,left,seed)
                    np.testing.assert_array_equal(native.action(rt,left,seed,m),baseline)
                    cache[key]=m
                shifted=native.memory(rt,right,seed)
                np.testing.assert_array_equal(native.action(rt,right,seed,shifted),raw)
                result=measurements(rt,cache[key],shifted,right,seed,baseline,raw,bank,basis)
                original=float(np.mean((np.asarray(old_plan["plans"]["current_both"])[:4,:3]-baseline[:4,:3])**2)**.5)
                np.testing.assert_allclose(result["errors"]["all_current"],original,rtol=0,atol=1e-12)
                rows.append(dict(case=case,clean=parent,task=ep["task"],phase=label,**result))
        if len(rows)%16==0:
            print("STAGED_BAND_RESULTS",len(rows),flush=True)
    return rows


def starts(rt,bank,basis):
    from v273_wrist_region_action_causality import diagnose as native
    from v369_local_background_memory.probe import archived

    p=fit.checked()
    cache,rows={},[]
    for r in p["clean"]:
        obs,expected,state=archived(r)
        mem=native.memory(rt,obs,r["policy_seed"])
        np.testing.assert_array_equal(native.action(rt,obs,r["policy_seed"],mem),expected)
        cache[r["task_index"],r["init_state_id"]]=(mem,state,expected,r["policy_seed"])
    scored={r["case"]:r for r in read(fit.BASE/"verified.json")["archive_background"]}
    for r in p["background"]:
        obs,expected,state=archived(r)
        cm,cstate,clear,seed=cache[r["task_index"],r["init_state_id"]]
        assert seed==r["policy_seed"]
        np.testing.assert_array_equal(state,cstate)
        mem=native.memory(rt,obs,seed)
        np.testing.assert_array_equal(native.action(rt,obs,seed,mem),expected)
        result=measurements(rt,cm,mem,obs,seed,clear,expected,bank,basis)
        prior=scored[r["case_id"]]
        assert prior["edited_layer_views"]==result["applied_layer_views"]
        np.testing.assert_allclose([result["errors"][k] for k in ("background","actual_envelope")],
                                   prior["errors"],rtol=2e-6,atol=1e-9)
        rows.append(dict(case=r["case_id"],task=r["task_index"],phase="start",**result))
    return rows


@torch.no_grad()
def run(mode):
    from v259_gallery_attention import probe as gallery
    from v273_wrist_region_action_causality import diagnose as native
    from v316_frozen_fixture_probe_integrity.run import FrozenCheckpointFingerprint
    from contextlib import nullcontext

    assert "H100" in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    p=checked()
    out=BASE/f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    with (TemporaryDirectory(prefix="researcher_spatial_bands_",dir="/tmp") if mode=="staged" else nullcontext()) as tmp:
        if mode=="staged":
            for suite in ("clean","plus"):
                subprocess.run([sys.executable,"-B","-u","-m","v376_spatial_band_causality.probe",
                                "render",suite,tmp],check=True)
        source=gallery.checked()
        rt=native.restored(out,p,source["source_checkpoint"],source)
        finger=FrozenCheckpointFingerprint()
        initial=finger(rt.model)
        assert initial==source["source_checkpoint"]["fingerprint"]
        rt.model.eval().requires_grad_(False)
        bank,basis=stats_bank("cuda"),spatial.basis("cuda")
        rows=staged(rt,tmp,bank,basis) if mode=="staged" else starts(rt,bank,basis)
        assert finger(rt.model)==initial
    assert len(rows)==(48 if mode=="staged" else 40)
    write(out/"completed.json",dict(utc=now(),mode=mode,plan=p["identity_sha256"],rows=rows,
                                    frozen=True,baseline_actions_exact=True,optimizer_updates=0,new_rollouts=0))


def audit(start_job,stage_job):
    p=checked()
    output={}
    sources={}
    for job,mode in ((start_job,"start"),(stage_job,"staged")):
        slurm_done(job)
        file=BASE/f"GPU_{job}/completed.json"
        d=read(file)
        assert d["plan"]==p["identity_sha256"] and d["mode"]==mode
        assert d["frozen"] and d["baseline_actions_exact"] and d["optimizer_updates"]==d["new_rollouts"]==0
        sources[str(file)]=sha(file)
        for phase in (["start"] if mode=="start" else old.PHASES):
            rows=[r for r in d["rows"] if r["phase"]==phase]
            assert [r["case"] for r in rows]==list(p["start_cases"] if phase=="start" else p["stage_cases"])
            groups=defaultdict(list)
            for r in rows:
                e=r["errors"]
                groups[r["task"]].append(e["coarse_matched"]-e["detail_matched"])
            x=np.array([np.mean(v) for v in groups.values()])
            rng=np.random.default_rng(376)
            boot=x[rng.integers(0,len(x),(10000,len(x)))].mean(1)
            active=[r for r in rows if r["applied_cosine_to_clean_coarse"] is not None]
            realised=[r["matched_realized_rms"] for r in rows]
            assert all(d["coarse_matched"]>0 and d["detail_matched"]>0 for d in realised)
            output[phase]=dict(cases=len(rows),task_count=len(groups),
                error_medians={k:float(np.median([r["errors"][k] for r in rows])) for k in rows[0]["errors"]},
                component_median_energy_fraction=np.median([r["oracle_energy_fraction"] for r in rows],axis=0).tolist(),
                matched_coarse_minus_detail_task_mean=float(x.mean()),paired_task_95=np.quantile(boot,[.025,.975]).tolist(),
                matched_realized_coarse_over_detail_range=[float(x) for x in np.quantile(
                    [d["coarse_matched"]/d["detail_matched"] for d in realised],[0.,.5,1.])],
                applied_nonzero=len(active),envelope_median_alignment_cosine=float(np.median(
                    [r["applied_cosine_to_clean_coarse"] for r in active])) if active else None)
    write(BASE/"verified.json",dict(utc=now(),plan=p["identity_sha256"],results=output,sources=sources,
                                    new_rollouts=0,train_updates=0))
    print(output,flush=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","render","run","audit"))
    parser.add_argument("args",nargs="*")
    a=parser.parse_args()
    {"freeze":freeze,"render":render,"run":run,"audit":audit}[a.stage](*a.args)
