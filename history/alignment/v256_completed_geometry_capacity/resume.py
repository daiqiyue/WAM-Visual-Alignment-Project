"""Release only unused rollout allowances from two fully verified finished branches."""

from argparse import ArgumentParser
from functools import partial
from pathlib import Path
import subprocess
from unittest.mock import patch

from v33.common import ROOT, SHARED, digest, now, sha, write
from v110_key_selected_evaluation.dispatch_ood import observe
from v112_fresh_head_evaluation.budget import used_bytes
from v154_wrist_metric_correspondence.storage import EVAL_BYTES
from v227_clean_metric_geometry.depth import read
from v254_orientation_dispatch_recovery import resume as orientation, target_resume as target


BASE = Path(__file__).resolve().parent
PLAN = BASE/"plan.json"
CAPACITY_FAILURE = BASE/"capacity_failed_7222994.json"
ASSETS = SHARED/"assets/cosmos_visual_alignment"
FINISHED = ("v229_wrist_depth_policy","v232_wrist_height_policy")
WRITERS = ("geometry-recovered-plus","geometry-renderer-resume","geometry-height-eval-resume")
BRANCHES = {"orientation":(orientation,orientation.orientation.BASE),"target":(target,orientation.target.BASE)}
BASE_CAPACITY = {k:m.capacity for k,(m,_) in BRANCHES.items()}


def validate_terminal(job_ids):
    ids=sorted(job_ids)
    lines=subprocess.check_output(["sacct","-X","-n","-P","-j",",".join(ids),"-o","JobIDRaw,State,ExitCode"],text=True)
    states={j:(s,c) for j,s,c in (line.split("|") for line in lines.splitlines())}
    assert set(states)==set(ids) and set(states.values())=={("COMPLETED","0:0")}, states


def freeze():
    assert not PLAN.exists()
    old=CAPACITY_FAILURE
    assert observe("7222994")==("FAILED","1:0")
    assert sha(old)==sha(orientation.orientation.BASE/"development/team_capacity.json")
    failure=read(old)
    assert failure["projected"]>failure["cap"] and not failure["baseline"]["unregistered_project_writers"]
    files=[Path(__file__),BASE/"RECOVERY_CPU.sbatch",BASE/"RECOVERY_GPU.sbatch",orientation.PLAN,target.PLAN,old]
    evidence={}
    for folder in FINISHED:
        branch=ROOT/"alignment"/folder/"development"
        dispatch,paired,evaluation=(branch/f for f in ("dispatch.json","matched_results.json","plan.json"))
        p,proof,plan=map(read,(dispatch,paired,evaluation))
        assert p["status"]=="both_fixed_endpoints_independently_verified" and set(p["jobs"])==set(map(str,range(7)))
        assert proof["protocol"]==plan["protocol"] and len(proof["rows"])==len(plan["cases"])==140
        assert [r["case_id"] for r in proof["rows"]]==plan["cases"]
        trials=[]
        shards=[]
        for shard in range(7):
            f=branch/f"verified_shard{shard}.json"
            r=read(f)
            assert r["job"]==p["jobs"][str(shard)] and r["eval_plan_sha256"]==plan["identity_sha256"] and len(r["rows"])==20
            trials.extend((x["case_id"],x["success"]) for x in r["rows"])
            shards.append(f)
        assert trials==[(r["case_id"],r["candidate"]) for r in proof["rows"]]
        jobs={p["cpu_job"],*p["jobs"].values()}
        validate_terminal(jobs)
        occupied=used_bytes(ASSETS/folder/"evaluation")
        eligible=EVAL_BYTES-occupied
        old_budget=failure["baseline"]["other_native_branch_remaining_capacity"][folder]
        assert old_budget>=eligible>0
        evidence[folder]=dict(jobs=sorted(jobs),eligible_bytes=eligible,real_files_remain_on_disk=True,
                              evaluation_budget_bytes=EVAL_BYTES,measured_evaluation_bytes=occupied,paired_trials=140)
        files.extend((dispatch,paired,evaluation,*shards))
    p=dict(utc=now(),invariant="shared storage hard cap and actual occupied bytes remain unchanged",nothing_deleted=True,
           retired_unused_eval_only=evidence,sources={str(f):sha(f) for f in files})
    p["identity_sha256"]=digest(p)
    write(PLAN,p)
    print(p["identity_sha256"],sum(x["eligible_bytes"] for x in evidence.values()),flush=True)


def capacity(p,branch):
    state=BASE_CAPACITY[branch]()
    active=state["scoped_jobs"]
    assert not any(any(token in row["name"] for token in WRITERS) for row in active)
    credit={}
    for key,proof in p["retired_unused_eval_only"].items():
        validate_terminal(proof["jobs"])
        live_unused=max(0,EVAL_BYTES-used_bytes(ASSETS/key/"evaluation"))
        credit[key]=min(proof["eligible_bytes"],live_unused)
        assert state["other_native_branch_remaining_capacity"][key]>=credit[key]>=0
    state["before_finished_unused_release"]=state["projected_bytes"]
    state["finished_geometry_unused_eval_credit"]=credit
    state["projected_bytes"]-=sum(credit.values())
    state["admitted"]=not state["unregistered_project_writers"] and state["allocated_unique_inode"]<=state["limit"] and state["projected_bytes"]<=state["limit"]
    return state


def submit(branch,args):
    assert Path(args[-2])==BRANCHES[branch][1]/"DEVELOPMENT_GPU.sbatch" and args[-1] in set(map(str,range(7)))
    return orientation.SUBMIT([*args[:-2],str(BASE/"RECOVERY_GPU.sbatch"),branch,args[-1]])


def run(branch,shard):
    p=read(PLAN)
    assert p["identity_sha256"]==digest({k:v for k,v in p.items() if k!="identity_sha256"})
    assert p["nothing_deleted"] and all(sha(f)==h for f,h in p["sources"].items())
    module,_=BRANCHES[branch]
    with patch.object(module,"capacity",partial(capacity,p,branch)),patch.object(module,"submit",partial(submit,branch)):
        module.run(shard)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--freeze",action="store_true")
    cli.add_argument("--branch",choices=BRANCHES)
    cli.add_argument("--shard",type=int,choices=range(7))
    args=cli.parse_args()
    freeze() if args.freeze else run(args.branch,args.shard)
