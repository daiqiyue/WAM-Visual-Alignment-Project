"""Measure which current camera changes planned motion at a fixed pregrasp state."""

from argparse import ArgumentParser
from pathlib import Path
from statistics import median
import os

import numpy as np

from v33.common import allocation, digest, now, sha, write
from v33.evaluate import array_hash
from v116_view_intervention.probe import paired_inputs
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v250_background_pregrasp_replay import render_and_score as replay


BASE = Path(__file__).resolve().parent
PLAN = BASE/"plan.json"
RENDERER = "7222321"
ARMS = ("clean", "ood", "restore_external", "restore_wrist")
METRICS = ("translation", "rotation", "grip_changes", "recorded_translation")


def freeze():
    assert not PLAN.exists()
    protocol = read(replay.PLAN)
    paths = (Path(__file__), BASE/"capture.py", BASE/"DIAGNOSE_GPU.sbatch", BASE/"AUDIT_CPU.sbatch",
             replay.PLAN, replay.BASE/"registered_plan.json", replay.snapshots.PLAN)
    p = dict(utc=now(),source_renderer=RENDERER,render_plan=protocol["identity_sha256"],arms=ARMS,
             cases=protocol["cases_by_background"],leads=protocol["two_fixed_contact_leads"],
             primary="first four open-loop planned translations vs intact clean plan, same video and action seeds",
             secondary="rotations, gripper decisions, distance from original clean commands",
             test_data_diagnose_only=True,no_training=True,no_new_rollouts=True,
             sources={str(f):sha(f) for f in paths})
    p["identity_sha256"] = digest(p)
    write(PLAN,p)
    print(p["identity_sha256"],len(p["cases"]),flush=True)


def checked():
    p=read(PLAN)
    assert p["identity_sha256"] == digest({k:v for k,v in p.items() if k!="identity_sha256"})
    assert all(sha(f)==h for f,h in p["sources"].items()) and p["test_data_diagnose_only"] and p["no_training"]
    return p


def captured(p):
    path = BASE/f"capture_{p['source_renderer']}.json"
    cap = read(path)
    assert cap["temporary_only"] and cap["no_plus_fit"] and cap["render_plan"] == p["render_plan"]
    assert cap["capture_source_sha256"]==p["sources"][str(BASE/"capture.py")]
    assert set(cap["files"]) == set(p["cases"]) | set(p["cases"].values())
    return path, cap["files"]


def load_sample(row,lead,instruction):
    from wrappers.models import CurrentObservation

    assert sha(row["file"]) == row["sha256"] and sha(row["renderer_receipt"])==row["renderer_receipt_sha256"]
    proof = read(row["renderer_receipt"])["frames"][str(lead)]
    with np.load(row["file"],allow_pickle=False) as data:
        a,b,pose,masks,cameras=(data[f"{lead}_{name}"] for name in ("image","wrist","pose","masks","cameras"))
    assert [array_hash(a),array_hash(b)]==proof["rgb"] and array_hash(pose)==proof["proprio"]
    assert [array_hash(masks),array_hash(cameras)]==[proof["mask"],proof["cameras"]]
    proof.update(wrist_mask=array_hash(masks[1]),wrist_camera=array_hash(cameras[1]))
    return CurrentObservation(a,b,pose,instruction),proof


def actions(rt,current,seed):
    import torch

    cpu,gpu = torch.get_rng_state(),torch.cuda.get_rng_state()
    a = rt.predict_action(current,seed)
    assert a.shape==(8,7) and np.isfinite(a).all()
    assert torch.equal(cpu,torch.get_rng_state()) and torch.equal(gpu,torch.cuda.get_rng_state())
    assert rt.model.action_model.routing_trace == list(range(8))*4 and rt.model.action_model._memories is None
    return a


def run():
    import torch
    from v67_arps.utils import fingerprint
    from v92_checkpoint_io.checkpoint import load
    from v124_future_noise_medoid import screen

    alloc=allocation()
    p=checked()
    cap, obs=captured(p)
    old=read(replay.PLAN)
    wire,fixed,features,ref = replay.inputs(read(replay.BASE/"registered_plan.json")["snapshot_job"])
    assert old==wire and fixed["matched_pairs"]==p["cases"] and p["render_plan"]==wire["identity_sha256"]
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    job=os.environ["SLURM_JOB_ID"]
    out=BASE/f"GPU_{job}"
    out.mkdir()
    rt=screen.restore(out/"runtime",screen.checked())
    point=features["source_checkpoint"]
    assert load(point["receipt"],rt,read(features["checkpoint_plan"]))["step"]==10000
    assert fingerprint(rt.model)==point["fingerprint"] and rt.teacher is None
    rows,cache = {},{}
    with torch.no_grad():
        for case,parent in p["cases"].items():
            rec=fixed["episodes"][parent]
            instruction=features["cases"][case]["actual"]["instruction"]
            assert instruction==features["cases"][parent]["actual"]["instruction"]
            assert sha(rec["actions"])==fixed["sources"][rec["actions"]]
            recorded=np.load(rec["actions"],allow_pickle=False)
            for lead,frame in zip(p["leads"],rec["frames"],strict=True):
                seed=250000+10000*rec["task"]+100*rec["init_id"]+frame
                if (parent,lead) not in cache:
                    a,stamp=load_sample(obs[parent],lead,instruction)
                    plan=actions(rt,a,seed)
                    if not cache:
                        assert np.array_equal(plan,actions(rt,a,seed))
                    cache[parent,lead]=(a,stamp,plan)
                a,u,plan=cache[parent,lead]
                b,v=load_sample(obs[case],lead,instruction)
                assert all(u[k]==v[k] for k in ("frame","archive_state_hash","exact_physics_hash","proprio")) and u["rgb"]!=v["rgb"]
                assert u["frame"]==frame and u["archive_state_hash"]==ref["rows"][parent]["state_hashes"][str(frame)]
                inputs=paired_inputs(a,b)
                blocks={name:plan if name=="clean" else actions(rt,inputs[name],seed) for name in ARMS}
                for name,base,other in (("external","image","wrist"),("wrist","wrist_image","external")):
                    if np.array_equal(getattr(a,base),getattr(b,base)):
                        assert np.array_equal(blocks[f"restore_{name}"],blocks["ood"]) and np.array_equal(blocks[f"restore_{other}"],blocks["clean"])
                rows[f"{case}:{lead}"]=dict(case=case,paired_clean=parent,lead=lead,frame=frame,seed=seed,task=rec["task"],
                       backgrounds_differ=u["rgb"]!=v["rgb"],wrist_geometry_exact=all(u[k]==v[k] for k in ("wrist_mask","wrist_camera")),
                       blocks={k:x.tolist() for k,x in blocks.items()},recorded=recorded[frame:frame+8].tolist(),
                       exact_physics=u["exact_physics_hash"])
            if len(rows)%20==0:
                print("ACTION_PAIRS",len(rows),flush=True)
    assert len(rows)==80 and fingerprint(rt.model)==point["fingerprint"]
    write(out/"completed.json",dict(utc=now(),job=job,node=alloc["NodeList"],plan=p["identity_sha256"],capture=sha(cap),
          exact_checkpoint=point["receipt"]["sha256"],training_updates=0,scored_rollouts=0,rows=rows))


def metrics(obs,clean,recorded):
    d=obs[:4]-clean[:4]
    return dict(translation=float(np.sqrt(np.mean(d[:,:3]**2))), rotation=float(np.sqrt(np.mean(d[:,3:6]**2))),
                grip_changes=int(np.count_nonzero((obs[:,6]>=.5)!=(clean[:,6]>=.5))),
                recorded_translation=float(np.sqrt(np.mean((obs[:4,:3]-recorded[:4,:3])**2))))


def report(rows):
    tasks=sorted({r["task"] for r in rows})
    draws=np.random.default_rng(251).integers(0,len(tasks),(10000,len(tasks)))
    output={}
    for key in METRICS:
        result={}
        for arm in ARMS:
            values=[r["metrics"][arm][key] for r in rows]
            by=[np.mean([r["metrics"][arm][key]-r["metrics"]["ood"][key] for r in rows if r["task"]==task]) for task in tasks]
            result[arm]=dict(median=median(values),paired_task_mean_delta_from_ood=float(np.mean(by)),
                             paired_task_ci95=np.quantile(np.asarray(by)[draws].mean(1),(.025,.975)).tolist(),
                             lower_than_ood=sum(r["metrics"][arm][key]<r["metrics"]["ood"][key] for r in rows))
        output[key]=result
    return dict(cases=len(rows),tasks=len(tasks),metrics=output)


def audit(gpu):
    slurm_done(gpu)
    p=checked()
    cap, observations=captured(p)
    source=BASE/f"GPU_{gpu}"/"completed.json"
    x=read(source)
    assert x["plan"]==p["identity_sha256"] and x["capture"]==sha(cap) and x["training_updates"]==x["scored_rollouts"]==0
    proofs={k:read(r["renderer_receipt"]) for k,r in observations.items()}
    assert set(x["rows"])=={f"{case}:{lead}" for case in p["cases"] for lead in p["leads"]}
    rows=[]
    for row in x["rows"].values():
        a,b = (proofs[i]["frames"][str(row["lead"])] for i in (row["paired_clean"],row["case"]))
        assert a["exact_physics_hash"]==b["exact_physics_hash"]==row["exact_physics"] and a["rgb"]!=b["rgb"]
        value={k:np.asarray(v) for k,v in row["blocks"].items()}
        reference=np.asarray(row["recorded"])
        assert all(v.shape==(8,7) and np.isfinite(v).all() for v in (*value.values(),reference))
        rows.append(dict(task=row["task"],lead=row["lead"],case=row["case"],metrics={k:metrics(v,value["clean"],reference) for k,v in value.items()}))
    output={lead:report([r for r in rows if r["lead"]==lead]) for lead in p["leads"]}
    path=BASE/"verified.json"
    assert not path.exists()
    write(path,dict(utc=now(),status="completed",plan=p["identity_sha256"],source_sha256=sha(source),
                   new_policy_rollouts=0,training_updates=0,results=output,rows=rows))
    # Only the temp diagnostic files identified in the capture receipt are removed.
    names=[Path(row["file"]) for row in observations.values()]
    parent=BASE/f"temporary_{p['source_renderer']}"
    assert all(fn.parent==parent and fn.suffix==".npz" for fn in names)
    assert all(sha(row["file"])==row["sha256"] for row in observations.values())
    for path in names:
        path.unlink()
    parent.rmdir()
    print({lead:obj["metrics"]["translation"] for lead,obj in output.items()},flush=True)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("freeze","run","audit"))
    cli.add_argument("gpu",nargs="?")
    p=cli.parse_args()
    if p.stage=="freeze": freeze()
    elif p.stage=="run": run()
    else: audit(p.gpu)
