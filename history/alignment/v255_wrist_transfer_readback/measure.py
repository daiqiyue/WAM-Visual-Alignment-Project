"""Read the full frozen teacher and student maps at existing clean checkpoints."""

from argparse import ArgumentParser
from collections import defaultdict
import os
from pathlib import Path
import subprocess

import numpy as np

from v33.common import allocation, digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v182_joint_object_localization.probe import GRID
from v216_contact_direct import production as native_prod
from v227_clean_metric_geometry.depth import read
from v246_pregrasp_target_localization import recover_and_compare as source
from v248_wrist_target_residual import production, qualify
from v252_clean_teacher_confidence.probe import fit_maps, load


BASE = Path(__file__).resolve().parent
PLAN = BASE/"plan.json"
NATIVE = native_prod.OUT/"GPU_7214347_matched_native/completed.json"
ACTIVE = production.OUT/"GPU_7221851"
MID = ("anchor_10000", "aligned_12500", "native_15000")


def freeze():
    assert not PLAN.exists()
    plan = production.checked()
    fixed, extract = source.checked()
    slurm_done(qualify.TEACHER_JOB)
    slurm_done(qualify.AUDIT_JOB)
    accounting = subprocess.check_output(["sacct","-X","-n","-P","-j","7214347","-o","JobIDRaw,State,ExitCode"],text=True)
    assert accounting.strip()=="7214347|COMPLETED|0:0", accounting
    fit_dir = source.BASE/f"comparison_GPU_{qualify.TEACHER_JOB}"
    files = {s:fit_dir/f"{s}.npz" for s in ("train","validation")}
    inputs = read(fit_dir/"completed.json")
    assert inputs["plan"] == extract["identity_sha256"] and all(sha(f)==inputs["sources"][str(f)] for f in files.values())
    train,held = (load(fixed,s,files[s]) for s in files)
    assert not set(train["episode"]) & set(held["episode"])
    prior,target = fit_maps(train,np.ones(len(train["episode"]),dtype=bool),held["states"],held["visual"])
    rt = plan["held_labels"]
    assert len(rt)==len(target)==47 and len(set(held["episode"]))==24
    fixed_prior=np.array([r["prior"] for r in rt])
    prior_roundoff=float(np.abs(fixed_prior-prior).max())
    assert prior_roundoff<=1.e-12 and np.array_equal(fixed_prior.argmax(1),prior.argmax(1))
    points=[]
    for i,r in enumerate(held["rows"]):
        assert r["window"]==rt[i]["window"] and rt[i]["target"]==r["views"]["wrist_image"]["target"]["center"]
        points.append(dict(window=r["window"], lead_band=r["lead_band"], center=rt[i]["target"], prior=rt[i]["prior"],teacher=target[i].tolist()))
    native = read(NATIVE)
    assert native["original_clean_only"] and native["point"]["step"]==15000 and native["point"]["full_restore_exact"]
    native_plan=native_prod.PLAN
    assert read(native_plan)["identity_sha256"]==native["plan"]
    mid_proof=ACTIVE/"checkpoint_12500_receipt.json"
    mid=read(mid_proof)
    assert mid["exact_training_resume_available"] and sha(mid["path"])==mid["sha256"]
    arms=dict(anchor_10000=dict(step=10000,receipt=plan["checkpoint"]["receipt"],fingerprint=plan["checkpoint"]["fingerprint"],plan=plan["anchor_plan"]),
              aligned_12500=dict(step=12500,receipt=mid,plan=str(production.PLAN)),
              native_15000=dict(**native["point"],plan=str(native_plan)))
    signed=(Path(__file__),BASE/"READ_GPU.sbatch",BASE/"AUDIT_CPU.sbatch",production.PLAN,
            production.OUT/"verified_12500.json",mid_proof,NATIVE,native_plan,source.PLAN,fit_dir/"completed.json",*files.values())
    p=dict(utc=now(),original_clean_only=True,points=points,arms=arms,delayed="aligned_15000 once job 7221851 completes",
           frozen_teacher_maps=True, restored_prior_max_roundoff=prior_roundoff,
           localization_control="prior only, zero teacher residual", data_fit_episodes=len(set(train["episode"])),
           sources={str(f):sha(f) for f in signed})
    p["identity_sha256"]=digest(p)
    write(PLAN,p)
    print(p["identity_sha256"],len(points),flush=True)


def checked():
    p=read(PLAN)
    assert p["identity_sha256"]==digest({k:v for k,v in p.items() if k!="identity_sha256"})
    assert p["original_clean_only"] and all(sha(f)==h for f,h in p["sources"].items())
    return p


def source_points(p,phase):
    if phase=="mid":
        return {k:p["arms"][k] for k in MID}
    slurm_done("7221851")
    done=read(ACTIVE/"completed.json")
    assert done["new_updates"]==5000 and done["point"]["step"]==15000 and done["point"]["full_restore_exact"]
    assert done["plan"]==production.checked()["identity_sha256"]
    return dict(aligned_15000=dict(done["point"],plan=str(production.PLAN)))


def run(phase):
    import torch
    from v6.data import Windows
    from v67_arps.utils import fingerprint
    from v92_checkpoint_io.checkpoint import load as restore_model
    from v124_future_noise_medoid import screen
    from v157_clean_carried_regions.probe import assert_reader

    node=allocation()
    assert "H100" in torch.cuda.get_device_name().upper()
    p=checked()
    choices=source_points(p,phase)
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    job=os.environ["SLURM_JOB_ID"]
    out=BASE/f"GPU_{job}"
    out.mkdir()
    rt=screen.restore(out/"runtime",screen.checked())
    projection=torch.randn(2048,64,generator=torch.Generator().manual_seed(24601)).cuda()/8
    fitted=production.checked()["vision_weight"]
    weight=torch.tensor(fitted[:-1],device="cuda",dtype=torch.float32)
    b=fitted[-1]
    data=Windows("validation")
    result={}
    for arm,snapshot in choices.items():
        receipt=restore_model(snapshot["receipt"],rt,read(snapshot["plan"]))
        assert receipt["step"]==snapshot["step"] and rt.teacher is None
        del receipt
        before=fingerprint(rt.model)
        assert "fingerprint" not in snapshot or before==snapshot["fingerprint"]
        rt.model.eval()
        rows=[]
        with torch.no_grad():
            for i,f in enumerate(p["points"]):
                window=f["window"]
                sample=data.at(window)
                assert sample["split"]==window["split"]=="validation"
                c=sample["current"]
                seed=production.wrist_seed(window)
                hs,contract=rt.action_conditioning_pass(c,seed)
                assert not contract["GT_future_in_condition"]
                mem=rt.memories(hs,c)[0]
                if i==0:
                    assert_reader(rt,sample,seed,mem)
                values=qualify.wrist_prediction(mem,projection,weight,b).cpu().numpy().tolist()
                cmd=rt.predict_action(c,seed)
                assert cmd.shape==(8,7) and np.isfinite(cmd).all()
                rows.append(dict(window=window,seed=seed,map=values,action=cmd.tolist()))
        assert before==fingerprint(rt.model)
        result[arm]=dict(checkpoint_sha256=snapshot["receipt"]["sha256"],no_updates=True,rows=rows)
        print("WRIST_MAPS_VERIFIED", arm,len(rows),flush=True)
    write(out/"completed.json",dict(utc=now(),gpu=job,node=node["NodeList"],phase=phase,plan=p["identity_sha256"],
          no_training=True,no_rollouts=True,all_input_from_original_clean_validation=True,models=result))


def per_sample(row,target,ahead):
    q=np.array(row["map"]); f=np.array(target["teacher"]); prior=np.array(target["prior"])
    assert q.shape==f.shape==prior.shape==(196,) and np.isfinite([q,f,prior]).all()
    norm=float(np.linalg.norm(q-q.mean())*np.linalg.norm(f-f.mean()))
    err=lambda z: float(256*np.linalg.norm(GRID[z.argmax()]-target["center"]))
    command,reference=np.array(row["action"]),np.array(ahead["action"])
    return dict(teacher_mse=float(np.mean((q-f)**2)),zero_residual_mse=float(np.mean(f**2)),
                centered_cosine=float(np.dot(q-q.mean(),f-f.mean())/max(norm,1.e-12)), argmax_px=err(prior+q),
                teacher_argmax_px=err(prior+f), prior_argmax_px=err(prior),
                action_rms_from_anchor=float(np.sqrt(np.mean((command[:4,:6]-reference[:4,:6])**2))))


def audit(phase,job,mid_job):
    p=checked()
    slurm_done(job)
    file=BASE/f"GPU_{job}/completed.json"
    new=read(file)
    assert new["plan"]==p["identity_sha256"] and new["phase"]==phase and new["no_training"] and new["no_rollouts"]
    srcs=[file]; results=new["models"]
    if phase!="mid":
        slurm_done(mid_job)
        old=BASE/f"GPU_{mid_job}/completed.json"
        initial=read(old)
        assert initial["phase"]=="mid" and initial["plan"]==p["identity_sha256"]
        srcs.append(old); results.update(initial["models"])
    groups={}
    refs=results["anchor_10000"]["rows"]
    for arm,measure in results.items():
        points=[]
        for r,f,b in zip(measure["rows"],p["points"],refs,strict=True):
            assert r["window"]==f["window"]==b["window"] and r["seed"]==b["seed"]
            points.append(dict(window=r["window"],lead_band=f["lead_band"],**per_sample(r,f,b)))
        groups[arm]=points
    scores={}
    prior=groups["anchor_10000"]
    for arm,rows in groups.items():
        each=defaultdict(list)
        for i,r in enumerate(rows):
            each[r["window"]["episode_index"]].append(i)
        draw=np.random.default_rng(255).integers(0,len(each),(10000,len(each)))
        avg={k:float(np.mean([np.mean([rows[i][k] for i in ids]) for ids in each.values()]))
             for k in rows[0] if k not in ("window","lead_band")}
        delta=np.array([np.mean([rows[i]["teacher_mse"]-prior[i]["teacher_mse"] for i in ids]) for ids in each.values()])
        scores[arm]=dict(episodes=len(each),windows=len(rows),mean=avg,mse_change_paired95=np.quantile(delta[draw].mean(1),(.025,.975)).tolist())
    if "aligned_15000" in results:
        assert len(groups)==4
    else:
        assert set(groups)==set(MID)
    output=BASE/f"verified_{phase}.json"
    assert not output.exists()
    write(output,dict(utc=now(),plan=p["identity_sha256"],status="completed",no_policy_updates=True,
                      sources={str(f):sha(f) for f in srcs},results=scores,per_sample=groups))
    print(scores,flush=True)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("freeze","run","audit"))
    cli.add_argument("phase",choices=("mid","end"),nargs="?")
    cli.add_argument("job",nargs="?")
    cli.add_argument("mid_job",nargs="?")
    args=cli.parse_args()
    if args.stage=="freeze": freeze()
    elif args.stage=="run": run(args.phase)
    else: audit(args.phase,args.job,args.mid_job)
