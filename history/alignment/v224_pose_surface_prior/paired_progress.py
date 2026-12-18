"""Compare only the directly scored shards accepted by the active controllers."""

from collections import Counter
import json
from pathlib import Path
import subprocess

from v33.common import ROOT, SHARED, now, sha, write


BASE=Path(__file__).resolve().parent
POSE=BASE/"development"
NATIVE=ROOT/"alignment/v216_contact_direct/development/matched_native"
ANCHOR=ROOT/"alignment/v184_query_free_wrist_policy/development/verified_paired_10k_clean20_plus120.json"
ASSETS=SHARED/"assets/cosmos_visual_alignment/v224_pose_surface_prior/evaluation/rollouts"
IDENTITY=("case_id","task_index","suite","category","init_state_id","policy_seed","protocol_sha256")


def read(path):
    return json.loads(path.read_bytes())


def statuses(jobs):
    rows=subprocess.check_output(["sacct","-X","-n","-P","-j",",".join(jobs),"-o","JobID,State,ExitCode"],text=True)
    return {job:(state,code) for job,state,code in (line.split("|") for line in rows.splitlines())}


def load_proofs(base):
    plan=read(base/"plan.json")
    dispatch=read(base/"dispatch.json")
    files=[]
    for shard in range(7):
        path=base/f"verified_shard{shard}.json"
        if path.exists():
            files.append((shard,path,read(path)))
    if not files:
        return {},plan,{}
    verified=statuses([r["job"] for _,_,r in files])
    rows,sources={},{}
    for shard,path,proof in files:
        assert proof["job"]==dispatch["jobs"][str(shard)] and verified[proof["job"]]==("COMPLETED","0:0")
        assert proof["eval_plan_sha256"]==plan["identity_sha256"] and len(proof["rows"])==20
        assert [r["case_id"] for r in proof["rows"]]==plan["cases"][shard*20:(shard+1)*20]
        for row in proof["rows"]:
            assert row["case_id"] not in rows and row["checkpoint_sha256"]==plan["point"]["receipt"]["sha256"]
            rows[row["case_id"]]=row
        sources[str(path)]=sha(path)
    return rows,plan,sources


def usage(row):
    base=ASSETS/row["suite"]/row["case_id"]
    trace=[json.loads(s) for s in (base/"workspace_prior_trace.jsonl").read_text().splitlines()]
    action=[json.loads(s) for s in (base/"action_trace.jsonl").read_text().splitlines()]
    length=(row["steps"]+7)//8
    assert [r["chunk"] for r in action]==[r["chunk"] for r in trace]==list(range(length))
    assert all((r["cells"]==0 and not r["changed_projection_elements"]) or
               (2<=r["cells"]<=32 and len(r["changed_projection_elements"])==4) for r in trace)
    return dict(chunks=length,intervened=sum(any(r["changed_projection_elements"]) for r in trace),
                selected=sum(r["cells"]>0 for r in trace),first_chunk_intervened=bool(any(trace[0]["changed_projection_elements"])))


def run():
    pose,plan,one=load_proofs(POSE)
    native,other,two=load_proofs(NATIVE)
    old=read(ANCHOR)
    assert old["complete_protocol"] and plan["protocol"]==other["protocol"]==old["protocol"]
    assert plan["point"]["receipt"]["sha256"]==old["checkpoints"]["candidate"]
    assert [r["case_id"] for r in old["rows"]]==plan["cases"]==other["cases"]
    metrics={}
    comparisons={"pose_vs_same_checkpoint":[],"native_15k_vs_original_v184":[]}
    for r in old["rows"]:
        for label,arms in (("pose_vs_same_checkpoint",pose),("native_15k_vs_original_v184",native)):
            actual=arms.get(r["case_id"])
            if actual is None:
                continue
            assert all(r[key]==actual[key] for key in IDENTITY)
            extra=usage(actual) if label=="pose_vs_same_checkpoint" else None
            comparisons[label].append(dict({key:r[key] for key in IDENTITY},base=r["candidate"],new=actual["success"],
                                             steps=actual["steps"],usage=extra))
    for method,rows in comparisons.items():
        metrics[method]={}
        for category in ("Clean","OOD","Background Textures","Light Conditions","Sensor Noise"):
            scope=[r for r in rows if category==r["category"] or (category=="OOD" and r["suite"]=="plus")]
            if not scope:
                continue
            flips=Counter((r["base"],r["new"]) for r in scope)
            metrics[method][category]=dict(cases=len(scope),base=sum(r["base"] for r in scope),new=sum(r["new"] for r in scope),
                                           gains=flips[0,1],regressions=flips[1,0])
            if method=="pose_vs_same_checkpoint":
                metrics[method][category]["intervened_action_chunks"]=sum(r["usage"]["intervened"] for r in scope)
                metrics[method][category]["total_action_chunks"]=sum(r["usage"]["chunks"] for r in scope)
    if sum(map(len,comparisons.values())):
        file=BASE/f"verified_prefix_pose{len(pose)}_native{len(native)}.json"
        evidence=dict(utc=now(),scope="only exact audited direct development cases",metrics=metrics,
                      case_rows=comparisons,source_sha256={**one,**two,str(ANCHOR):sha(ANCHOR)},protocol=plan["protocol"])
        if not file.exists():
            write(file,evidence)
        print(file,metrics,flush=True)
    else:
        print("no verified shards available",flush=True)


if __name__=="__main__": run()
