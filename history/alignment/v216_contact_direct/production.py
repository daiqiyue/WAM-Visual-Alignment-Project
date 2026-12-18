"""Full two-arm original-clean contact alignment with a locked direct endpoint."""

import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import sleep
from unittest.mock import patch

import numpy as np

from v33.common import ROOT, SHARED, digest, now, sha, write
from v107_action_key_main.common import assert_training_allowed
from v110_key_selected_evaluation.dispatch_ood import observe, submit
from v111_scratch_multilayer_head.common import storage_snapshot_lock
from v112_fresh_head_evaluation.budget import used_bytes
from v154_wrist_metric_correspondence.storage import EVAL_BYTES, TRAIN_BYTES
from v166_clean_object_motion_readout.probe import read, slurm_done
from v215_contact_policy import experiment as trial


BASE = Path(__file__).resolve().parent
OUT = BASE / "production"
PLAN = OUT / "plan.json"
ASSETS = SHARED / "assets/cosmos_visual_alignment/v216_contact_direct"
ARMS = trial.ARMS
START = trial.START
LAST = START + trial.FULL
TEAM_LIMIT = 400_000_000_000
PREVIOUS_WRITERS = {
    "v202": "v202_joint_response_training",
    "v210": "v210_foreground_direct_trial",
}
PARENT_EVAL = (ROOT/"alignment/v184_query_free_wrist_policy"/"development"
               /"verified_paired_10k_clean20_plus120.json")


def checked():
    p = read(PLAN)
    assert p["identity_sha256"] == digest({k:v for k,v in p.items() if k!="identity_sha256"})
    assert p["original_clean_only"] and all(sha(path)==h for path,h in p["sources"].items())
    return p


def array_node():
    array = os.environ["SLURM_ARRAY_JOB_ID"]
    index = os.environ["SLURM_ARRAY_TASK_ID"]
    element = f"{array}_{index}"
    raw = subprocess.check_output(["scontrol","show","job","-o",element],text=True).strip()
    assert len(raw.splitlines())==1
    field = dict(word.split("=",1) for word in raw.split() if "=" in word)
    assert field["ArrayJobId"]==array and field["ArrayTaskId"]==index
    assert field["JobId"]==os.environ["SLURM_JOB_ID"] and field["NodeList"]!="(null)"
    assert field["Account"]=="ece" and field["Partition"]=="coe-gpu" and field["QOS"]=="coe-ice"
    present = os.environ.get("SLURMD_NODENAME")
    assert present is None or present==field["NodeList"]
    return field["NodeList"]


def project_jobs():
    live = subprocess.check_output(["squeue","-r","-u",str(os.getuid()),"-h",
                                    "-o","%i|%j|%T|%Z"],text=True)
    jobs = []
    for line in live.splitlines():
        job,name,state,directory = line.split("|",3)
        if directory.startswith("/") and Path(directory).is_relative_to(ROOT):
            jobs.append(dict(job=job,name=name,state=state))
    return jobs


def room():
    """Deduplicated occupied blocks plus the registered writers' remaining maxima."""
    jobs = project_jobs()
    allowed = ("v202-joint-response-", "v210-foreground-direct-", "v215-contact-", "v216-contact-direct-",
               "v217-visual-proprio-check")
    unknown = [row for row in jobs if not row["name"].startswith(allowed)]
    raw = subprocess.check_output(["du","--summarize","--block-size=1","--",str(SHARED)],text=True)
    actual = int(raw.split("\t",1)[0])
    previous = {}
    for version,branch in PREVIOUS_WRITERS.items():
        directory = ASSETS.parent/branch
        previous[version] = {
            stage:max(0,limit-used_bytes(directory/stage))
            for stage,limit in (("training",TRAIN_BYTES),("evaluation",EVAL_BYTES))
        }
    residual = {
        arm:{stage:max(0,limit-used_bytes(ASSETS/stage/arm))
             for stage,limit in (("training",TRAIN_BYTES),("evaluation",EVAL_BYTES))}
        for arm in ARMS
    }
    after = project_jobs()
    unexpected = [row for row in after if not row["name"].startswith(allowed)]
    forecast = actual + sum(sum(v.values()) for v in (*previous.values(),*residual.values()))
    return dict(utc=now(),allocated_unique_inode=actual,limit=TEAM_LIMIT,existing_reservations=previous,
                residual_arm_reservations=residual,projected_bytes=forecast,
                admitted=forecast<=TEAM_LIMIT and not unknown and not unexpected,
                scoped_jobs=after,unregistered_project_writers=unknown+unexpected,
                original_assets_preserved=True)


def admit():
    from v121_adapter_interpolation import evaluation as reference
    from v129_motion_correspondence import development as native_10k

    assert_training_allowed()
    assert not os.environ.get("CUDA_VISIBLE_DEVICES")
    OUT.mkdir(exist_ok=True)
    with (OUT/"admit.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not PLAN.exists() and not (OUT/"submission.json").exists()
        first = trial.checked()
        launch = read(trial.BASE/"submission.json")
        summary = trial.BASE/"verified.json"
        audit_sources = []
        if observe(launch["audit"])!=("COMPLETED","0:0"):
            submitted = trial.BASE/"recovery_execution.json"
            replacement = read(submitted)
            assert replacement["earlier_audit"]==launch["audit"] and replacement["train_array"]==launch["train_array"]
            handle = replacement["audit"]
            slurm_done(handle)
            body = trial.BASE/f"array_node_recovery_{handle}.json"
            corrected = read(body)
            assert corrected["array"]==launch["train_array"] and corrected["plan"]==first["identity_sha256"]
            assert corrected["receipt_sha256"]==sha(summary) and corrected["original_receipts_preserved"]
            audit_sources = [submitted,body]
        else:
            slurm_done(launch["audit"])
        audited = read(summary)
        assert audited["plan"]==first["identity_sha256"] and audited["original_clean_only"]
        assert audited["initial_all_scores_equal"] and audited["new_rollouts"]==audited["team_disk_writes"]==0
        prefixes, initial = {}, {}
        inputs = [Path(__file__),BASE/"development.py",BASE/"paired_eval.py",BASE/"TRAIN_GPU.sbatch",
                  BASE/"DEVELOPMENT_CPU.sbatch",BASE/"DEVELOPMENT_GPU.sbatch",BASE/"PAIRED_CPU.sbatch",
                  trial.PLAN,summary,trial.BASE/"submission.json",reference.MANIFEST,PARENT_EVAL,
                  *audit_sources,*map(Path,first["sources"])]
        for arm in ARMS:
            proof = audited["arms"][arm]
            assert proof["updates"] == trial.SHORT and proof["clean_episodes"] == 308
            trace = trial.BASE/f"GPU_{proof['job']}_{arm}"/"updates.jsonl"
            receipt = trace.with_name("completed.json")
            report = read(receipt)
            start = trace.with_name("initial.json")
            assert sha(receipt)==proof["receipt_sha256"] and sha(trace)==report["update_sha256"]
            assert sha(start)==report["initial_sha256"]
            prefixes[arm] = str(trace)
            initial[arm] = str(start)
            inputs.extend((trace,receipt,start))
        manifest, protocol = reference.checked()
        old, _ = native_10k.checked()
        parent = read(PARENT_EVAL)
        assert parent["complete_protocol"] and parent["protocol"]==protocol["identity_sha256"]
        assert parent["checkpoints"]["candidate"]==first["precursor_sha256"]
        p = dict(utc=now(),original_clean_only=True,native_784=True,new_updates_per_arm=trial.FULL,
                 steps_per_arm=trial.FULL,qualification_train_plan=first["identity_sha256"],short_traces=prefixes,
                 short_initial_checks=initial,
                 weight=first["weight"],contact_feature_receipt=first["contact_feature_receipt"],
                 contact_readout=first["contact_readout"],validation_indices=first["validation_indices"],
                 schedule=first["schedule"],cases=manifest["case_ids"],protocol=protocol["identity_sha256"],
                 control_10k=old["models"]["matched_native"]["receipt"]["sha256"],
                 parent_10k=first["precursor_sha256"],parent_readback=str(PARENT_EVAL),
                 sources={str(path):sha(path) for path in inputs})
        assert len(p["schedule"])==trial.FULL and len(p["cases"])==140 and p["weight"]>0
        with storage_snapshot_lock():
            capacity = room()
            write(OUT/"capacity_at_admission.json",capacity)
            if not capacity["admitted"]:
                write(OUT/"admission.json",dict(utc=now(),status="not_run_capacity",**{
                    k:capacity[k] for k in ("allocated_unique_inode","limit","projected_bytes")
                }))
                return
            p["identity_sha256"] = digest(p)
            write(PLAN,p)
        own = os.environ["SLURM_JOB_ID"]
        registry = dict(utc=now(),admission=own,plan=p["identity_sha256"],jobs={})

        def queue(key,args):
            while True:
                handle = submit(args)
                if handle:
                    registry["jobs"][key] = handle
                    write(OUT/"submission_in_progress.json",registry)
                    return handle
                write(OUT/"scheduler_wait.json",dict(utc=now(),reason="QOSMaxSubmitJobPerUserLimit",
                                                    waiting_for=key,admission=own,already_submitted=registry["jobs"]))
                sleep(45)

        array = queue("training",[f"--dependency=afterok:{own}","--kill-on-invalid-dep=yes",str(BASE/"TRAIN_GPU.sbatch")])
        evaluators = {}
        for arm in ARMS:
            handle = queue(arm,[f"--dependency=afterok:{array}","--kill-on-invalid-dep=yes",
                                str(BASE/"DEVELOPMENT_CPU.sbatch"),arm])
            evaluators[arm] = handle
        dependency = ":".join(evaluators.values())
        results = queue("paired_results",[f"--dependency=afterok:{dependency}","--kill-on-invalid-dep=yes",
                                           str(BASE/"PAIRED_CPU.sbatch")])
        write(OUT/"submission.json",dict(utc=now(),admission=own,training=array,evaluators=evaluators,
                                        paired_results=results,plan=p["identity_sha256"]))
        print("CONTACT_DIRECT_JOBS",array,evaluators,results,flush=True)


def persist(runtime,opt,coverage,plan,out,arm):
    from v92_checkpoint_io.checkpoint import save
    destination = ASSETS/"training"/arm/f"checkpoint_{LAST}.pt.gz"
    with TemporaryDirectory(prefix="v216_model_",dir="/tmp") as temporary:
        staged = Path(temporary)/destination.name
        receipt = save(staged,runtime,opt,LAST,coverage,plan)
        assert receipt["bytes"]+4096<=TRAIN_BYTES
        with storage_snapshot_lock():
            remaining = room()
            write(out/"capacity_at_save.json",remaining)
            assert remaining["admitted"]
            destination.parent.mkdir(parents=True,exist_ok=True)
            partial = destination.with_suffix(".gz.partial")
            assert not destination.exists() and not partial.exists()
            try:
                with staged.open("rb") as source,partial.open("xb") as target:
                    shutil.copyfileobj(source,target,length=8<<20)
                assert sha(partial)==receipt["sha256"]
                partial.replace(destination)
            except BaseException:
                if partial.exists():
                    partial.unlink()
                raise
    return dict(receipt,path=str(destination))


def train():
    import torch
    from v34.verify_training import same_values
    from v92_checkpoint_io.checkpoint import load
    from v98_native_relation_qualification.qualify import state
    from v168_clean_object_motion_alignment import qualify as native
    from v179_dense_wrist_alignment.qualify import direct_wrist

    assert_training_allowed()
    node = array_node()
    assert "H100" in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    plan = checked()
    lock = trial.probe.checked()
    arm = ARMS[int(os.environ["SLURM_ARRAY_TASK_ID"])]
    job = os.environ["SLURM_JOB_ID"]
    out = OUT/f"GPU_{job}_{arm}"
    out.mkdir()
    params, train_targets, val_targets = trial.fit_head(plan,lock)

    def tensors(values):
        return tuple(torch.as_tensor(v,device="cuda",dtype=torch.bool if v.dtype==np.bool_ else torch.float32)
                     for v in values)

    head, training, validation = (tensors(v) for v in (params,train_targets,val_targets))
    projection = torch.randn((2048,trial.probe.DIM),generator=torch.Generator().manual_seed(trial.probe.SEED)).cuda()/trial.probe.DIM**.5
    runtime = native.restore(out/"runtime",native.native_plan())
    opt = native.optimizer(runtime)
    point = lock["checkpoint"]
    assert load(point["receipt"],runtime,read(lock["checkpoint_plan"]),opt)["step"]==START and runtime.teacher is None
    assert native.fingerprint(runtime.model)==point["fingerprint"]
    frozen_prefix = [json.loads(line) for line in Path(plan["short_traces"][arm]).read_text().splitlines()]
    assert len(frozen_prefix)==trial.SHORT
    held = lock["records"]["validation"]
    initial = trial.scores(native,runtime,plan,held,projection,head,validation)
    assert initial==read(plan["short_initial_checks"][arm])
    write(out/"initial.json",initial)
    data = native.Windows("train")
    weight = plan["weight"] if arm=="bilateral_contact" else 0.

    def auxiliary(memory,item,row,unused,projector,head):
        i = row["index"]
        return trial.qualify.differentiable_loss(memory,projector,*(a[i] for a in training),*head)

    gradient = None
    log = out/"updates.jsonl"
    with patch.multiple(native,auxiliary=auxiliary,seed=trial.contact_seed,assert_current=direct_wrist), log.open("x",buffering=1) as stream:
        for i,spec in enumerate(plan["schedule"]):
            record = native.update(runtime,opt,data,spec,weight,None,projection,head,gradient is None)
            if i<len(frozen_prefix):
                assert record==frozen_prefix[i],record["step"]
            gradient = gradient or record["gradient"]
            stream.write(json.dumps(record)+"\n")
            step = record["step"]
            if (step-START)%100==0:
                print("CONTACT_DIRECT_ACTUAL_STEP",arm,step,flush=True)
            if step in (START+2500,LAST):
                write(out/f"validation_{step}.json",trial.scores(native,runtime,plan,held,projection,head,validation))
    coverage = data.coverage_report()
    assert coverage["unique_episodes"]==308 and coverage["split"]=="train" and bool(gradient)==bool(weight)
    receipt = persist(runtime,opt,coverage,plan,out,arm)
    fixture = native.Windows("validation").get(0)["current"]
    action, prior = runtime.predict_action(fixture,19), state(runtime,opt)
    fingerprint = native.fingerprint(runtime.model)
    with torch.no_grad():
        next(t for t in runtime.model.parameters() if t.requires_grad).add_(.01)
        next(iter(opt.state.values()))["exp_avg"].add_(.02)
        torch.rand(3,device="cuda")
    assert load(receipt,runtime,plan,opt)["step"]==LAST and same_values(state(runtime,opt),prior)
    assert np.array_equal(action,runtime.predict_action(fixture,19))
    endpoint = out/f"validation_{LAST}.json"
    point = dict(step=LAST,receipt=receipt,fingerprint=fingerprint,full_restore_exact=True,
                 validation=str(endpoint),validation_sha256=sha(endpoint))
    write(out/"completed.json",dict(utc=now(),job=job,arm=arm,plan=plan["identity_sha256"],node=node,
          original_clean_only=True,no_teacher_in_policy=True,new_rollouts=0,new_updates=trial.FULL,coverage=coverage,
          prefix_reproduced=trial.SHORT,updates_sha256=sha(log),point=point,gradient=gradient))


def endpoints():
    d = read(OUT/"submission.json")
    ary = d["training"]
    slurm = subprocess.check_output(["sacct","-X","-j",ary,"-n","-P",
                                     "-o","JobIDRaw,JobID,State,ExitCode,NodeList"],text=True)
    paths = {}
    for line in slurm.splitlines():
        job,label,state,code,node = line.split("|")
        if label.startswith(ary+"_"):
            assert (state,code)==("COMPLETED","0:0")
            arm = ARMS[int(label.split("_")[-1])]
            receipt = OUT/f"GPU_{job}_{arm}"/"completed.json"
            found = read(receipt)
            assert (found["job"],found["arm"],found["node"])==(job,arm,node)
            paths[arm] = receipt
    assert set(paths)==set(ARMS)
    return paths


def preview():
    assert not os.environ.get("CUDA_VISIBLE_DEVICES")
    result = room()
    result["read_only_preview"] = True
    result["holds_reservation"] = False
    output = BASE/f"capacity_preview_{os.environ['SLURM_JOB_ID']}.json"
    assert not output.exists()
    write(output,result)
    print(result,flush=True)


if __name__=="__main__":
    if sys.argv[1:]==["--admit"]:
        admit()
    elif sys.argv[1:]==["--preview"]:
        preview()
    else:
        assert len(sys.argv)==1
        train()
