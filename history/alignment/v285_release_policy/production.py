"""Train the independent, matched clean expert-release alignment policy."""

from argparse import ArgumentParser
from collections import defaultdict
import fcntl
from pathlib import Path
import re
from unittest.mock import patch

import numpy as np

from v33.common import ROOT, SHARED, digest, now, sha, write
from v110_key_selected_evaluation.dispatch_ood import observe
from v111_scratch_multilayer_head.common import storage_snapshot_lock
from v112_fresh_head_evaluation.budget import used_bytes
from v154_wrist_metric_correspondence.storage import EVAL_BYTES, TRAIN_BYTES
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v229_wrist_depth_policy import prepare as matched
from v237_grip_relative_surface.admit import command
from v256_completed_geometry_capacity.resume import validate_terminal
from v276_expert_release_waypoint import readout
from v280_release_action_alignment import qualify as supervision
from v282_placement_policy import production as object_policy


BASE = Path(__file__).resolve().parent
OUT = BASE / "production"
PLAN = OUT / "plan.json"
ALLOWANCES = BASE / "completed_allowances.json"
ASSETS = SHARED / "assets/cosmos_visual_alignment" / BASE.name
ARM = "clean_expert_release"
OBJECT_ASSETS = object_policy.ASSETS
OBJECT_PLAN = object_policy.PLAN
OBJECT_BASE = object_policy.BASE
OBJECT_CAPACITY = object_policy.capacity
CREDITS = {
    "v202_joint_response_training": ("existing_reservations", "v202", "evaluation"),
    "v210_foreground_direct_trial": ("existing_reservations", "v210", "evaluation"),
    "v224_pose_surface_prior": ("other_native_branch_remaining_capacity", "v224_pose_surface_prior"),
    "v226_anchored_workspace_attention": ("other_native_branch_remaining_capacity", "v226_anchored_workspace_attention"),
    "v238_gripper_filter_direct": ("gripper_filter_remaining_bytes",),
    "v263_wrist_mass_preserving": ("mass_remaining",),
}


def freeze_allowances():
    sources = {str(f):sha(f) for f in (Path(__file__), Path(object_policy.__file__), object_policy.CAPACITY)}
    credits = {}
    for branch, field in CREDITS.items():
        files, jobs = object_policy.finished_receipts(branch)
        path = ASSETS.parent / branch / "evaluation"
        occupied = used_bytes(path)
        assert 0 < occupied < EVAL_BYTES
        credits[branch] = dict(field=field,path=str(path),unused=EVAL_BYTES-occupied,terminal_jobs=jobs)
        sources.update({str(f):sha(f) for f in files})
    write(ALLOWANCES,dict(utc=now(),actual_files_preserved=True,credits=credits,sources=sources))


def capacity():
    p = read(ALLOWANCES)
    assert p["actual_files_preserved"] and all(sha(f)==h for f,h in p["sources"].items())
    state = OBJECT_CAPACITY()
    credits = {}
    for branch, item in p["credits"].items():
        validate_terminal(set(item["terminal_jobs"]))
        recorded = state
        for key in item["field"]:
            recorded = recorded[key]
        live = max(0,EVAL_BYTES-used_bytes(Path(item["path"])))
        credits[branch] = min(live,recorded,item["unused"])
    finalizer=(OBJECT_BASE/"finalize_submission.txt").read_text().strip()
    done=observe(finalizer)==("COMPLETED","0:0")
    # Release rollouts wait for the object branch's last shared writer.
    # Reserve its compact endpoint, rollout evidence and midpoint during admission.
    missing=0
    if not done:
        for file in ("checkpoint_12500.pt.gz","checkpoint_15000.pt.gz"):
            missing += max(0,TRAIN_BYTES-used_bytes(OBJECT_ASSETS/"training"/file))
        missing += max(0,EVAL_BYTES-used_bytes(OBJECT_ASSETS/"evaluation"))
    current=state["projected_bytes"]+missing-sum(credits.values())
    state.update(release_credits=credits, outstanding_object_commitment=missing,
                 projected_bytes=current, object_shared_writer_terminal=done)
    state["admitted"]=(not state["unregistered_project_writers"] and
                       state["allocated_unique_inode"] <= state["limit"] and current <= state["limit"])
    return state


def checked():
    p = read(PLAN)
    assert p["identity_sha256"] == digest({k:v for k,v in p.items() if k!="identity_sha256"})
    assert p["original_clean_only"] and p["no_plus_fit"] and all(sha(f)==h for f,h in p["sources"].items())
    return p


def freeze():
    from v107_action_key_main.common import assert_training_allowed

    assert_training_allowed()
    assert not PLAN.exists() and re.fullmatch("[a-z_]+",ARM)
    if not ALLOWANCES.exists():
        freeze_allowances()
    initial=matched.checked()
    object_branch=read(OBJECT_PLAN)
    anchor=read(supervision.PLAN)
    approved=supervision.BASE/"verified.json"
    verifier=read(approved)
    gpu,cpu=(supervision.BASE/"submission.txt").read_text().splitlines()
    for job in (gpu,cpu):
        slurm_done(job)
    proof=supervision.BASE/f"GPU_{gpu}/completed.json"
    assert verifier["status"]=="completed" and verifier["no_new_policy_updates"]
    assert verifier["plan"]==anchor["identity_sha256"] and verifier["source"]==sha(proof)
    assert verifier["examples"]==anchor["probe_count"]==18
    assert anchor["source_checkpoint"]==initial["checkpoint"]==object_branch["checkpoint"]
    labels=read(readout.LABELS)
    assert labels["original_clean_only"] and labels["plan"]==read(readout.PLAN)["identity_sha256"]
    assert len(labels["parquet_sha256"])==379
    split={r["episode_index"]:(r["split"],r["task_index"]) for r in read(ROOT/"dataset_split_v3.json")["episodes"]}
    groups=defaultdict(list)
    for row in labels["rows"]:
        w=row["window"]
        assert split[w["episode_index"]]==(w["split"],w["task_index"])
        groups[w["split"]].append(dict(window=w,design=readout.parts(row)["proprio"].tolist(),target=row["target_m"]))
    train,held=(groups[s] for s in ("train","validation"))
    episodes={r["window"]["episode_index"] for r in train}
    assert [len(train),len(held),len(episodes)]==[470,103,246]
    assert not episodes & {r["window"]["episode_index"] for r in held}
    order=matched.label_order(train)
    index={(r["window"]["episode_index"],r["window"]["frame"]):i for i,r in enumerate(train)}
    ranks=[index[r["window"]["episode_index"],r["window"]["frame"]] for r in order]
    assert len(set(ranks))==len(ranks)==len(train)
    schedule=[dict(spec,wrist=ranks[(i//4)%len(ranks)] if i%4==3 else None)
              for i,spec in enumerate(initial["schedule"])]
    assert len(schedule)==5000 and len({r["window"]["episode_index"] for r in schedule})==308
    assert set(r["wrist"] for r in schedule if r["wrist"] is not None)==set(ranks)
    assert all({k:r[k] for k in ("index","key","window")}=={k:s[k] for k in ("index","key","window")}
               for r,s in zip(schedule,object_branch["schedule"],strict=True))
    files=(Path(__file__),Path(object_policy.__file__),Path(supervision.__file__),OBJECT_PLAN,matched.PLAN,
           supervision.PLAN,approved,proof,readout.PLAN,readout.LABELS,ALLOWANCES, ROOT/"dataset_split_v3.json",
           *(BASE/f for f in ("ADMIT_CPU.sbatch","TRAIN_GPU.sbatch","DEVELOPMENT_CPU.sbatch","DEVELOPMENT_GPU.sbatch")))
    p={k:initial[k] for k in ("checkpoint","anchor_plan","control","validation_indices","cases","protocol")}
    p.update(utc=now(),arm=ARM,original_clean_only=True,no_plus_fit=True,training_labels=train,held_labels=held,
             design="original recorded gripper release waypoint; no added terminal labels",
             new_updates=5000,endpoint=15000,schedule=schedule,auxiliary_weight=verifier["fixed_auxiliary_weight"],
             gradient_qualification=read(proof)["rows"],
             vision_weight=np.concatenate([np.asarray(x).ravel() for x in anchor["frozen_readout"]]).tolist(),
             maximum_shared_reservation=TRAIN_BYTES+EVAL_BYTES,sources={str(f):sha(f) for f in files})
    with storage_snapshot_lock():
        state=capacity()
        forecast=state["projected_bytes"]+TRAIN_BYTES+EVAL_BYTES
        write(OUT/"capacity_at_admission.json",dict(utc=now(),baseline=state,projected_bytes=forecast))
        assert state["admitted"] and forecast <= state["limit"], forecast
        p["identity_sha256"]=digest(p)
        write(PLAN,p)
    print("RELEASE_MATCHED_PLAN",p["identity_sha256"],forecast,flush=True)


def calibration(runtime,dataset,plan,projection,weights,params):
    rows=plan["gradient_qualification"]
    assert len(rows)==18 and all(r["future_gradient_zero"] for r in rows)
    return plan["auxiliary_weight"],rows


def admit():
    OUT.mkdir(exist_ok=True)
    with (OUT/"launch.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        assert not (OUT/"submission.json").exists()
        if not PLAN.exists():
            freeze()
        p=checked()
        object_policy.preflight(p)
        prior=(OBJECT_BASE/"finalize_submission.txt").read_text().strip()
        gpu=command("sbatch","--hold","--parsable",str(BASE/"TRAIN_GPU.sbatch")).split(";")[0]
        cpu=None
        try:
            dependency=f"afterok:{gpu}:{prior}"
            cpu=command("sbatch","--hold","--parsable",f"--dependency={dependency}","--kill-on-invalid-dep=yes",
                        str(BASE/"DEVELOPMENT_CPU.sbatch")).split(";")[0]
            assert gpu.isdecimal() and cpu.isdecimal()
            write(OUT/"submission.json",dict(utc=now(),training_job=gpu,direct_job=cpu,dependency=dependency,
                  new_updates=5000,identity_sha256=p["identity_sha256"]))
        except BaseException:
            command("scancel",gpu,*([cpu] if cpu else []))
            raise
        command("scontrol","release",cpu)
        command("scontrol","release",gpu)
        print("RELEASE_POLICY_SUBMITTED",gpu,cpu,dependency,flush=True)


def train():
    with patch.multiple(object_policy, OUT=OUT, checked=checked, reference_calibration=calibration):
        object_policy.train()


def development(shard):
    with patch.multiple(object_policy, BASE=BASE, OUT=OUT, PLAN=PLAN, ARM=ARM, ASSETS=ASSETS,
                        checked=checked, capacity=capacity):
        object_policy.development(shard)


if __name__=="__main__":
    a=ArgumentParser(description=__doc__)
    a.add_argument("stage",choices=("admit","train","development"))
    a.add_argument("--shard",type=int,choices=range(7))
    args=a.parse_args()
    if args.stage=="development":
        development(args.shard)
    else:
        {"admit":admit,"train":train}[args.stage]()
