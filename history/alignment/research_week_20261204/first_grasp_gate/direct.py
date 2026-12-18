"""Execute the switched paths of the first-grasp guard on real official starts."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from unittest.mock import patch
import os

import numpy as np

from ..camera_geometry_gate.qualify import read,sha,write
from ..layout_support_diagnostic.broad_failure_stages import RECEIPTS
from .fit import DETECTOR,FIT,HERE
from .monitor import PACKET,decision
from .shadow import PLAN,QUALIFIED,checked

LOCK=HERE/"direct_lock.json"


def freeze():
    broad=checked()
    audit=HERE/"shadow_verified.json"
    shadow=read(audit)
    assert shadow["lock"]==sha(PLAN) and len(shadow["rows"])==320 and shadow["new_policy_rollouts"]==0
    assert all(sha(Path(p))==h for p,h in shadow["sources"].items())
    sources=[Path(__file__),HERE/"GPU.sbatch",PLAN,FIT,DETECTOR,QUALIFIED,audit,RECEIPTS]
    chosen={}
    for row in shadow["rows"]:
        if row["switch"] is None:
            continue
        record=broad["records"][row["case"]]
        p=Path(row["receipt"])
        assert record["receipt"]==str(p) and sha(p)==record["digest"]
        chosen[row["case"]]=row
        sources.append(p)
    for p,digest in read(RECEIPTS)["receipts"].items():
        path=Path(p)
        row=read(path)
        if row["condition"]=="native" and row["case"] in chosen:
            assert sha(path)==digest
            chosen[row["case"]]["native"]=str(path)
            sources.append(path)
    assert all("native" in r for r in chosen.values())
    order=sorted(chosen)
    partitions=([order[:1]]+[order[i:i+6] for i in range(1,len(order),6)]) if order else []
    write(LOCK,dict(sources={str(p):sha(p) for p in sources},selected=chosen,partitions=partitions,
                    plus_training_inputs=0,checkpoint=broad["checkpoint"]))
    print("First-grasp direct opportunities",len(order),flush=True)


def contract():
    p=read(LOCK)
    assert p["plus_training_inputs"]==0
    assert all(sha(Path(k))==h for k,h in p["sources"].items())
    return p


class LiveGuard:
    def __init__(self,policy,native_action):
        self.policy=policy
        self.act=policy.action
        self.native_action=native_action
        self.fit=read(FIT)
        self.allowed=set(read(QUALIFIED)["eligible"])
        self.detector=read(DETECTOR)
        self.reset()

    def reset(self):
        self.poses=[]
        self.commands=[]
        self.monitor=None
        self.switch=None
        self.check_observation=None

    def __call__(self,current,seed):
        step=PACKET*self.policy.calls
        task=self.policy.names.get(current.instruction)
        if task in self.allowed and self.policy.choice in (None,"retrieval") and self.monitor is None:
            self.poses.append(current.proprio.copy())
            if step and step<=self.fit["horizons"][str(task)]:
                self.monitor=decision(self.commands,self.poses,self.fit["horizons"][str(task)],self.detector,
                                      self.fit["floors"][str(task)])
                if self.monitor and self.monitor["would_return"]:
                    assert self.policy.selected is not None and step<len(self.policy.selected["cmd"])
                    self.switch=step
                    self.check_observation=current.proprio.tolist()
        elif not step:
            self.poses.append(current.proprio.copy())
        if self.switch is not None:
            p=self.native_action(self.policy,current,seed)
        else:
            p=self.act(current,seed)
        self.commands.extend(np.where(p[:,6]>=.5,-1,1).tolist())
        return p


def run(slot):
    from ..heldout_reporting import confirm_execution as actor

    plan=contract()
    broad=checked()
    out=HERE/f"direct_GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    with actor.live(plan["checkpoint"],out) as (allocation,policy,registration):
        guard=LiveGuard(policy,actor.renderer.old.Policy.action)
        with actor.renderer.renderer(out/"renderer",policy.ext.rt.mode) as (process,pipe):
            with patch.object(policy,"action",guard):
                for cid in plan["partitions"][slot]:
                    wanted=plan["selected"][cid]
                    case=broad["records"][cid]["case"]
                    reference=read(Path(wanted["receipt"]))
                    native=read(Path(wanted["native"]))
                    assert reference["first"]==native["first"]
                    first=actor.pre_action(pipe,case,reference["first"])
                    assert first==reference["first"]
                    guard.reset()
                    dest=actor.condition_directory(out/cid,"guarded")
                    final=actor.run_arm(case,first,"guarded","router",native["first_packet"],policy,registration,process,pipe,
                                        dest,sha(LOCK),plan["checkpoint"]["digest"])
                    assert final["choice"]=="retrieval" and guard.switch==wanted["switch"] and guard.monitor==wanted["monitor"]
                    np.testing.assert_array_equal(guard.check_observation,wanted["check_observation"])
                    before=Path(wanted["receipt"]).with_name("actions.npy")
                    after=dest/"actions.npy"
                    assert sha(before)==reference["assets"]["actions.npy"] and sha(after)==final["assets"]["actions.npy"]
                    act=np.load(after,allow_pickle=False)
                    assert len(act)>guard.switch
                    np.testing.assert_array_equal(act[:guard.switch],np.load(before,allow_pickle=False)[:guard.switch])
                    write(dest/"guard_verified.json",dict(lock=sha(LOCK),source=sha(dest/"verified.json"),case=cid,
                        before=reference["success"],after=final["success"],steps=final["steps"],identity_prefix=guard.switch))
                    print("Matched direct first-grasp guard",cid,reference["success"],final["success"],guard.switch,flush=True)
    write(out/"completed.json",dict(lock=sha(LOCK),partition=slot,cases=plan["partitions"][slot],job=allocation["JobId"]))


def report():
    plan=contract()
    shadow=read(HERE/"shadow_verified.json")
    grouped=Counter()
    rows=[]
    for r in shadow["rows"]:
        name=r["case"]
        old=r["original"]
        receipt=None
        score=old
        if name in plan["selected"]:
            p,=HERE.glob(f"direct_GPU_*/{name}/guarded/router/guard_verified.json")
            value=read(p)
            assert value["lock"]==sha(LOCK) and value["source"]==sha(p.with_name("verified.json"))
            assert value["identity_prefix"]==r["switch"] and value["before"]==old
            score=value["after"]
            receipt=str(p)
        group=r["category"]
        for key,v in (("n",1),("original",old),("guarded",score),("wins",score and not old),("losses",old and not score)):
            grouped[group,key]+=int(v)
        rows.append(dict(case=name,category=group,original=old,guarded=score,receipt=receipt))
    categories=sorted({r["category"] for r in rows})
    fields=("n","original","guarded","wins","losses")
    result={g:{k:grouped[g,k] for k in fields} for g in categories}
    result["OOD all seven"]={k:sum(grouped[g,k] for g in categories if g!="Clean") for k in fields}
    assert sum(r["receipt"] is not None for r in rows)==len(plan["selected"])
    write(HERE/"direct_verified.json",dict(lock=sha(LOCK),result=result,original_scores_reused=320-len(plan["selected"]),
           new_rollouts=len(plan["selected"]),plus_training_inputs=0,rows=rows))
    print(result,flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("freeze","run","report"))
    p.add_argument("slot",nargs="?",type=int)
    a=p.parse_args()
    if a.mode=="freeze":
        freeze()
    elif a.mode=="run":
        run(a.slot)
    else:
        report()
