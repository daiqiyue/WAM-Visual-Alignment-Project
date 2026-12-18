"""Audit placement predicate entry while the original demonstrated object remains held."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import subprocess
from unittest.mock import patch

import numpy as np

from v33.common import digest, now, sha, write
from v227_clean_metric_geometry.depth import read
from v275_clean_placement_displacement import labels as verified

BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
TASKS = (8,9)
PARTS = 4
WINDOWS = (8,48)


def choose(trace, current, archive, goals):
    if not current["completed"]:
        return [], {"replay_endpoint_unverified":1}
    predicate, = (p for p in goals if p[0].lower()=="in")
    g = goals.index(predicate)
    name = predicate[1]
    j = current["names"].index(name)
    assert current["movable"][j]
    x = current["positions"][:,j]
    body = current["pose"]
    contact = np.array([s[1][j] for s in trace])
    goal = np.array([s[-1][g] for s in trace],dtype=bool)
    assert len(x)==len(contact)==len(goal)
    if not goal.any():
        return [], {"goal_entry_only_after_last_observation":1}
    at = int(np.flatnonzero(goal)[0])
    counts = Counter(entry_seen=1, first_entry_while_bilateral=int(contact[at]==3),
                     first_entry_within_final_eight=int(at+8>=len(x)))
    entered = [f for f,a in archive.items() if at <= f <= min(at+8,len(x)-1) and goal[at:f+1].all() and body[f]
               and "image" in verified.registered(a,name,x[f])]
    if not entered:
        counts["no_verified_entry_image"] += 1
        return [],dict(counts)
    end = min(entered)
    rows=[]
    for t in sorted(archive):
        if not (0<=t<at and WINDOWS[0]<=end-t<=WINDOWS[1] and body[t] and not goal[t] and contact[t]==3):
            continue
        if np.count_nonzero(contact[max(0,t-3):t+1]==3)<2:
            continue
        views=verified.registered(archive[t],name,x[t])
        movement=x[end]-x[t]
        if views and np.linalg.norm(movement)>=.02:
            rows.append(dict(frame=t,entry=end,first_entry=at,still_held_at_entry=bool(contact[end]==3),
                             current_views=views,object=name,predicate=predicate,displacement_world_m=movement.tolist()))
    counts["observations_of_entry_verified"]+=1
    counts["has_supervision"]+=int(bool(rows))
    return rows,dict(counts)


def fixture():
    length=35
    x=np.zeros((length,1,3))
    x[21:,0,0]=.05
    goals=[["in","box","caddy"]]
    trace=[(None,[3],z.tolist(),[i>=21]) for i,z in enumerate(x)]
    assert choose(trace,dict(completed=False),{},goals)[1]["replay_endpoint_unverified"]
    p=dict(completed=True,names=["box"],movable=[True],positions=x,pose=np.ones(length,bool))
    def frame(i):
        return dict(pose_ok=True,replay_object_xyz={"box":x[i,0].tolist()},views={"box":{"image":{"accepted":True}}})
    seq,c=choose(trace,p,{12:frame(12),24:frame(24)},goals)
    assert c["first_entry_while_bilateral"] and seq[0]["still_held_at_entry"] and seq[0]["entry"]==24


def freeze():
    fixture()
    assert not PLAN.exists()
    p, data=verified.checked()
    files=(Path(__file__),BASE/"REPLAY_CPU.sbatch",BASE/"AUDIT_CPU.sbatch",verified.PLAN,verified.RESULT,
           Path(verified.__file__))
    task_data={str(t):p["tasks"][str(t)] for t in TASKS}
    assert sum(x["episodes"] for x in task_data.values())==61
    out=dict(utc=now(), tasks=task_data, source=p["identity_sha256"], parts=PARTS, original_clean_only=True,
             current_lead_range=WINDOWS, title="same clean image, real In predicate and independently registered object, allow fingers to remain closed",
             no_supervision_without_visible_goal=True, new_policy_rollouts=0, sources={str(f):sha(f) for f in files})
    out["identity_sha256"]=digest(out)
    write(PLAN,out)
    print(out["identity_sha256"],flush=True)


def checked():
    p=read(PLAN)
    assert p["identity_sha256"]==digest({k:v for k,v in p.items() if k!="identity_sha256"})
    assert p["original_clean_only"] and all(sha(f)==h for f,h in p["sources"].items())
    return p


def group(index):
    task=TASKS[index//PARTS]
    part=index%PARTS
    return task,part


def run(index):
    p=checked()
    original, base=verified.checked()
    assert original["identity_sha256"]==p["source"]
    task,part=group(index)
    block=base["tasks"][task]
    chosen=block["cases"][part::PARTS]
    base["tasks"][task]=dict(block,cases=chosen)
    branch=dict(p,tasks={str(task):dict(p["tasks"][str(task)],episodes=len(chosen))})
    with patch.multiple(verified,BASE=BASE, checked=lambda:(branch,base),choose=choose):
        verified.run(task)


def audit(job):
    p=checked()
    result=subprocess.check_output(["sacct","-X","-n","-P","-j",job,"-o","JobID,JobIDRaw,State,ExitCode"],text=True)
    proof={}
    for l in result.splitlines():
        jid,raw,state,code=l.split("|")
        assert (state,code)==("COMPLETED","0:0")
        jid,index=jid.split("_")
        assert jid==job
        proof[int(index)]=raw
    assert set(proof)==set(range(PARTS*len(TASKS)))
    rows=[]
    sources={}
    for index,raw in sorted(proof.items()):
        task,_=group(index)
        path=BASE/f"CPU_{raw}_{task:02d}/completed.json"
        d=read(path)
        assert d["plan"]==p["identity_sha256"] and d["task"]==task and d["added_policy_rollouts"]==0
        sources[str(path)]=sha(path)
        for r in d["records"]:
            for w in r["candidates"]:
                assert r["endpoint_verified"] and WINDOWS[0]<=w["entry"]-w["frame"]<=WINDOWS[1]
                assert w["frame"]<w["first_entry"]<=w["entry"] and w["current_views"]
            rows.append(dict(task=task,**r))
    assert len({r["episode"] for r in rows})==len(rows)==61
    report={}
    for task in TASKS:
        report[str(task)]={}
        for split in ("train","validation"):
            values=[r for r in rows if (r["task"],r["split"])==(task,split)]
            c=Counter()
            for value in values:
                c.update(value["coverage"])
            report[str(task)][split]=dict(episodes=len(values),counts=dict(c),
                   qualified_windows=sum(len(r["candidates"]) for r in values))
    write(BASE/"verified.json",dict(utc=now(),status="completed",plan=p["identity_sha256"],report=report,rows=rows,
                                   sources=sources,new_policy_rollouts=0))
    print(report,flush=True)


if __name__=="__main__":
    a=ArgumentParser(description=__doc__)
    a.add_argument("stage",choices=("freeze","run","audit"))
    a.add_argument("key",nargs="?")
    args=a.parse_args()
    if args.stage=="freeze":
        freeze()
    elif args.stage=="run":
        run(int(args.key))
    else:
        audit(args.key)
