"""Replay the archived native updates and measure the missing 10,750-step control."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
from time import sleep

from v33.common import allocation, digest, now, sha, write
from v110_key_selected_evaluation.dispatch_ood import observe
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v331_current_spatial_edges import audit, milestone, train
from v332_spatial_teacher_transfer.probe import DINO3
from v333_dinov3_spatial_edges import experiment as dino3
from v335_spatial_video_gradient_cap import experiment as capped


BASE=Path(__file__).resolve().parent
PLAN=BASE/"plan.json"
STEPS=750
FIELDS=("step","key","action","video")
BRANCHES=(("dinov2",train.BASE,train.PLAN,"7233041"),
          ("dinov3",dino3.BASE,dino3.PLAN,"7233232"),
          ("capped",capped.BASE,capped.PLAN,"7233342"))


def prepare():
    p=train.checked()
    reference=train.baseline.NATIVE/"updates.jsonl"
    examples=p["schedule"][:STEPS]
    trace=milestone.read_complete_lines(reference)[:STEPS]
    assert len(trace)==len(examples)==STEPS
    for spec,row in zip(examples,trace,strict=True):
        assert spec["index"]+1==row["step"] and spec["key"]==row["key"]
        assert row["gradient"] is None and spec["window"]["split"]=="train"
    assert len({s["window"]["episode_index"] for s in examples})==308
    paths=(Path(__file__),BASE/"GPU.sbatch",BASE/"CPU.sbatch",train.PLAN,Path(train.__file__),
           Path(dino3.__file__),reference,train.baseline.NATIVE/"initial.json",
           DINO3/"model.safetensors",DINO3/"config.json",*(f for _,_,f,_ in BRANCHES))
    item=dict(utc=now(),native_plan=p["identity_sha256"],steps=STEPS,original_clean_only=True,
              no_teacher_in_optimisation=True,new_rollouts=0,reference=str(reference),
              sources={str(f):sha(f) for f in paths})
    item["identity_sha256"]=digest(item)
    assert not PLAN.exists()
    write(PLAN,item)


def checked():
    p=read(PLAN)
    assert p["identity_sha256"]==digest({k:v for k,v in p.items() if k!="identity_sha256"})
    assert all(sha(f)==h for f,h in p["sources"].items())
    assert p["steps"]==STEPS and p["original_clean_only"] and p["no_teacher_in_optimisation"]
    return p


def run():
    import numpy as np
    import torch

    from v6.data import Windows
    from v34.verify_training import same_values
    from v67_arps.utils import fingerprint
    from v92_checkpoint_io.checkpoint import load, save
    from v98_native_relation_qualification.qualify import state
    from v124_future_noise_medoid import screen
    from v168_clean_object_motion_alignment.qualify import optimizer

    node=allocation()
    assert "H100" in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    p=checked()
    native=train.checked()
    assert p["native_plan"]==native["identity_sha256"]
    out=BASE/f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    rt=screen.restore(out/"runtime",screen.checked())
    opt=optimizer(rt)
    initial=native["checkpoint"]
    assert load(initial["receipt"],rt,read(native["anchor_plan"]),opt)["step"]==10000
    assert fingerprint(rt.model)==initial["fingerprint"] and rt.teacher is None
    data=Windows("train")
    archive=milestone.read_complete_lines(Path(p["reference"]))[:STEPS]
    destination=out/"updates.jsonl"
    with destination.open("x",buffering=1) as stream:
        for spec,expected in zip(native["schedule"][:STEPS],archive,strict=True):
            row=train.step(rt,opt,data,spec,None,0.,False)
            assert all(row[k]==expected[k] for k in FIELDS),(row,expected)
            assert row["spatial"] is None and row["gradient"] is None
            stream.write(json.dumps(row)+"\n")
            if (row["step"]-10000)%50==0:
                print("NATIVE_CONTROL_REAL_UPDATE",row["step"]-10000,flush=True)
    coverage=data.coverage_report()
    assert coverage["split"]=="train" and coverage["unique_episodes"]==308
    fixed=fingerprint(rt.model)
    reference=train.validate(rt,train.teacher_model(),native)
    action=[{k:r[k] for k in ("key","mae","first_four")} for r in reference]
    version3=train.validate(rt,dino3.teacher(),native,action_reference=action)
    assert len(reference)==len(version3)==142 and fingerprint(rt.model)==fixed
    write(out/"validation_dinov2.json",reference)
    write(out/"validation_dinov3.json",version3)
    scene=Windows("validation").get(0)["current"]
    result=rt.predict_action(scene,19)
    receipt=save(out/"checkpoint_10750.pt.gz",rt,opt,10750,coverage,p)
    latest=state(rt,opt)
    assert load(receipt,rt,p,opt)["step"]==10750 and same_values(latest,state(rt,opt))
    assert np.array_equal(result,rt.predict_action(scene,19))
    write(out/"completed.json",dict(utc=now(),plan=p["identity_sha256"],node=node["NodeList"],
           actual_updates=STEPS,all_archived_action_video_losses_bitwise=True,restore_exact=True,
           train_only=True,teacher_used_only_in_validation=True,coverage=coverage,receipt=receipt,
           sources={str(f):sha(f) for f in (destination,out/"validation_dinov2.json",out/"validation_dinov3.json")}))


def compare(job):
    p=checked()
    slurm_done(job)
    run_dir=BASE/f"GPU_{job}"
    point=read(run_dir/"completed.json")
    assert point["plan"]==p["identity_sha256"] and point["actual_updates"]==STEPS
    assert point["all_archived_action_video_losses_bitwise"] and point["restore_exact"]
    assert point["train_only"] and point["teacher_used_only_in_validation"]
    assert sha(point["receipt"]["path"])==point["receipt"]["sha256"]
    assert all(sha(f)==h for f,h in point["sources"].items())
    reference={name:read(run_dir/f"validation_{name}.json") for name in ("dinov2","dinov3")}
    pending=list(BRANCHES)
    while pending:
        keep=[]
        for name,directory,plan_file,training_job in pending:
            stage_file=directory/"verified_stage_10750.json"
            destination=BASE/f"paired_10750_{name}.json"
            if destination.is_file():
                continue
            if not stage_file.is_file():
                status=observe(training_job)[0]
                if status not in ("PENDING","RUNNING","CONFIGURING","COMPLETING","not_yet_visible") and not stage_file.is_file():
                    raise RuntimeError(f"{name} is {status} without the independently verified stage")
                if not stage_file.is_file():
                    keep.append((name,directory,plan_file,training_job))
                    continue
            stage=read(stage_file)
            compared=read(plan_file)
            assert stage["confirmed_updates"]==STEPS and stage["plan"]==compared["identity_sha256"]
            assert stage["job"]==training_job and all(sha(f)==h for f,h in stage["evidence"].items())
            assert compared["schedule"]==read(train.PLAN)["schedule"]
            actual_path=directory/f"GPU_{training_job}_full/validation_10750.json"
            assert stage["evidence"][str(actual_path)]==sha(actual_path)
            metrics=audit.compare(read(actual_path),reference["dinov3" if name=="dinov3" else "dinov2"])
            write(destination,dict(utc=now(),name=name,native_job=job,training_job=training_job,same_budget=STEPS,
                  clean_only=True,not_a_closed_loop_result=True,metrics=metrics,
                  sources={str(stage_file):sha(stage_file),str(actual_path):sha(actual_path),
                           str(run_dir/"completed.json"):sha(run_dir/"completed.json")}))
            print("NATIVE_CONTROL_MATCHED_STAGE",name,metrics,flush=True)
        pending=keep
        if pending:
            sleep(30)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("prepare","run","compare"))
    cli.add_argument("job",nargs="?")
    a=cli.parse_args()
    if a.stage=="compare":
        compare(a.job)
    else:
        {"prepare":prepare,"run":run}[a.stage]()
