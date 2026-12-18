"""Apply frozen wide or restricted target search in the existing action policy."""

from argparse import ArgumentParser
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import traceback
from unittest.mock import patch
from zipfile import ZIP_DEFLATED,ZipFile

import numpy as np
from scipy.special import expit

from fit import HERE,PROJECT,SCENE,candidate_features,digest,infer,read,write
from prefix import MIN_SHIFT_CM,PLAN as PREFIX,models

DEVELOPMENT=PROJECT/"preclosure_reobserve/development_lock.json"
TRAIN_SCHEDULE=PROJECT/"preclosure_reobserve/clean_lock.json"
LOCK=HERE/"live_lock.json"
CONDITIONS=("restricted","wide")
SHARDS=8
CAP=.03
PACKET=8


def freeze():
    p=read(HERE/"prefix_verified.json")
    assert p["direct_admission"] and p["lock"]==digest(PREFIX)
    assert p["new_policy_rollouts"]==p["plus_training_inputs"]==p["protected_cases_read"]==0
    archive=read(PREFIX)
    control=read(DEVELOPMENT)
    assert control["plus_training_inputs"]==0
    files=[Path(__file__),HERE/"live_protocol.md",HERE/"live_gpu.sh",HERE/"prefix_verified.json",
           PREFIX,DEVELOPMENT,TRAIN_SCHEDULE,HERE/"weights.json",SCENE,HERE/"prefix.py",HERE/"fit.py"]
    rows={}
    for cid,d in archive["cases"].items():
        r=control["cases"][cid]
        assert d["case"]==r["case"] and d["reference"]==r["reference"] and r["choice"]=="retrieval"
        for path in (r["reference"],r["native"],d["actions"],d["initial"]):
            files.append(Path(path))
        rows[cid]=dict(r,actions=d["actions"],initial=d["initial"])
    safe_clean=sorted(k for k,r in rows.items() if r["category"]=="Clean")
    affected=p["summary"]["Background Textures"]["triggered_cases"]
    assert affected and len(rows)==55
    smoke=[safe_clean[0],sorted(affected)[0]]
    rest=sorted(set(rows)-set(smoke))
    write(LOCK,dict(sources={str(f):digest(f) for f in files},rows=rows,checkpoint=control["checkpoint"],
                    slots=[smoke,*[rest[k::SHARDS] for k in range(SHARDS)]],
                    max_update_m=CAP,minimum_update_cm=MIN_SHIFT_CM,step_limit=520,
                    plus_training_inputs=0,protected_cases_read=0))
    print("Frozen direct old-panel roster",smoke,len(rows),flush=True)


def checked():
    p=read(LOCK)
    assert all(digest(f)==h for f,h in p["sources"].items())
    assert p["plus_training_inputs"]==p["protected_cases_read"]==0
    return p


def correction_schedule(begin,close,reopen,finish,delta):
    end=min(reopen,close+25,finish)
    ticks=np.arange(begin,end)
    scale=np.minimum(np.minimum((ticks-begin+8)/16,(end-ticks)/8),1.)
    delta=np.asarray(delta)
    delta=delta*min(1.,CAP/max(float(np.linalg.norm(delta)),1e-12))
    return ticks,scale[:,None]*delta,delta


class Corrector:
    def __init__(self,policy,original,fallback,phases,cached,blend,scene,method):
        self.policy,self.fallback,self.native=policy,fallback,original
        self.phases,self.cached,self.blend=phases,cached,blend
        self.scene,self.method=scene,method
        self.events={}
        self.first={}
        self.trace=[]

    def __call__(self,current,seed):
        from research_week_20261204.local_grasp_likelihood.geometry import predict
        from research_week_20261204.preclosure_reobserve import development

        p=self.policy
        tick=p.calls*PACKET
        task=str(p.names.get(current.instruction))
        if tick==0:
            action=self.fallback(current,seed)
            if p.choice=="retrieval":
                donor=p.selected
                self.events=development.schedule(donor["cmd"][:,6],self.phases[task][str(donor["e"])])
                self.scene_roles={r["name"]:r for r in self.scene[task] if not r["fixed"]}
                roles={e["role"] for e in self.events.values()}&self.cached[task].keys()
                if roles:
                    grid=development.Reobserve.grid(self,current)
                    cal=p.cal[current.instruction]["geometry"]
                    for role in roles:
                        head=self.scene_roles[role]
                        points=np.asarray(head["points"])
                        x,_=candidate_features(grid,current.proprio,cal,points)
                        self.first[role]=predict(x.astype(float),np.asarray(head["prior"]),head["dino"])@points
            return action
        if tick not in self.events or self.fallback.switch is not None or self.fallback.early.switch is not None:
            return self.fallback(current,seed)
        event=self.events[tick]
        role=event["role"]
        if role not in self.first or tick>=len(p.selected["cmd"]):
            return self.fallback(current,seed)
        anchor=self.first[role]
        points,head=self.cached[task][role]
        cal=p.cal[current.instruction]["geometry"]
        x,visible=candidate_features(development.Reobserve.grid(self,current),current.proprio,cal,points)
        if self.method=="restricted":
            narrow=np.asarray(self.scene_roles[role]["points"])
            plane=points[np.argmin(np.abs(points[:,2]-narrow[:,2].mean())),2]
            inside=np.all((narrow[:,:2].min(0)<=points[:,:2]+1e-10)&
                          (points[:,:2]<=narrow[:,:2].max(0)+1e-10),axis=1)
            visible &= inside & (np.abs(points[:,2]-plane)<1e-9)
        if not visible.any():
            return self.fallback(current,seed)
        suggestion,signals,_=infer(head,x,visible,points,anchor)
        alpha=float(expit(np.r_[1,(signals-self.blend["mean"])/self.blend["scale"]]@self.blend["coef"]))
        delta=alpha*(suggestion[:2]-anchor[:2])
        magnitude=100*np.linalg.norm(delta)
        applied=None
        if magnitude>=MIN_SHIFT_CM:
            stop=min((e for e in self.events if e>tick),default=len(p.selected["cmd"]))
            indices,adjust,d=correction_schedule(tick,event["close_begin"],event["reopen"],stop,delta)
            if len(indices):
                p.shifts[indices,:2]+=adjust
                applied=d.tolist()
        self.trace.append(dict(tick=tick,role=role,suggested_xy_cm=delta.tolist(),magnitude_cm=float(magnitude),
                               applied_m=applied,fraction=alpha))
        return self.fallback(current,seed)


def receipts():
    records={}
    for path in sorted(HERE.glob("live_GPU_*.zip")):
        with ZipFile(path) as z:
            for name in z.namelist():
                if not name.endswith("/comparison.json"):
                    continue
                r=json.loads(z.read(name))
                assert r["lock"]==digest(LOCK)
                base=name.rsplit("/",1)[0]
                assert all(hashlib.sha256(z.read(f"{base}/{asset}")).hexdigest()==sha
                           for asset,sha in r["assets"].items())
                key=r["case"],r["arm"]
                assert key not in records
                records[key]=dict(r,archive=str(path),entry=name)
    return records


def run(slot):
    from research_week_20261204.heldout_reporting import confirm_execution as actor
    from research_week_20261204.later_grasp_gate import direct as later
    from research_week_20261204.layout_support_diagnostic.closure_timing import read_bank

    lock=checked()
    prior=receipts()
    if slot:
        assert all((cid,arm) in prior for cid in lock["slots"][0] for arm in CONDITIONS)
    cache,blend=models()
    phases=read(TRAIN_SCHEDULE)["events"]
    scene=read(SCENE)
    bank,_,_=read_bank()
    calibration=read(later.CALIBRATION)
    floors={t:calibration["floors"][str(t)] for t in read(later.shadow.LOCK)["qualified_clean_tasks"]}
    attempts=defaultdict(dict)
    for r in calibration["attempts"]:
        attempts[r["task"]][r["episode"]]=r
    path=HERE/f"live_GPU_{os.environ['SLURM_JOB_ID']}.zip"
    rejected={}
    with TemporaryDirectory(dir=os.environ.get("SLURM_TMPDIR","/tmp")) as work:
        root=Path(work)
        with actor.live(lock["checkpoint"],root) as (_,policy,registration):
            native=actor.renderer.old.Policy.action
            with actor.renderer.renderer(root/"renderer",policy.ext.rt.mode) as (process,pipe):
                for cid in lock["slots"][slot]:
                    item=lock["rows"][cid]
                    if all((cid,a) in prior for a in CONDITIONS):
                        continue
                    old=read(item["reference"])
                    reference=read(item["native"])
                    first=actor.pre_action(pipe,item["case"],old["first"])
                    before=np.load(item["actions"],allow_pickle=False)
                    for method in CONDITIONS:
                        if (cid,method) in prior:
                            continue
                        try:
                            fall=later.LaterGuard(policy,native,bank,floors,attempts)
                            guard=Corrector(policy,native,fall,phases,cache,blend,scene,method)
                            dest=actor.condition_directory(root/cid,method)
                            with patch.object(policy,"action",guard):
                                final=actor.run_arm(item["case"],first,method,"router",reference["first_packet"],policy,
                                                    registration,process,pipe,dest,digest(LOCK),lock["checkpoint"]["digest"])
                            assert final["choice"]=="retrieval" and final["first"]==old["first"]
                            after=np.load(dest/"actions.npy",allow_pickle=False)
                            triggered=[r["tick"] for r in guard.trace if r["applied_m"] is not None]
                            if triggered:
                                assert min(len(before),len(after))>min(triggered)
                                np.testing.assert_array_equal(before[:min(triggered)],after[:min(triggered)])
                            else:
                                np.testing.assert_array_equal(before,after)
                                assert final["success"]==old["success"]
                            assets={n:digest(dest/n) for n in ("actions.npy","initial_sim_state.npy","verified.json")}
                            for n in ("actions.npy","initial_sim_state.npy"):
                                assert final["assets"][n]==assets[n]
                            summary=dict(case=cid,arm=method,lock=digest(LOCK),success=bool(final["success"]),
                                         original_success=bool(old["success"]),triggered=triggered,
                                         changes=guard.trace,steps=final["steps"],reason=final["reason"],assets=assets)
                            tag=f"{cid}/{method}"
                            with ZipFile(path,"a",ZIP_DEFLATED) as z:
                                for n in assets:
                                    z.write(dest/n,f"{tag}/{n}")
                                z.writestr(f"{tag}/comparison.json",json.dumps(summary,allow_nan=False))
                            print(cid,method,summary["success"],triggered,flush=True)
                        except (AssertionError,RuntimeError,ValueError) as error:
                            rejected[f"{cid}/{method}"]=repr(error)
                            traceback.print_exc()
    if rejected:
        write(HERE/f"live_failed_{os.environ['SLURM_JOB_ID']}.json",dict(lock=digest(LOCK),errors=rejected))
    assert not rejected,sorted(rejected)


def report():
    lock=checked()
    final=receipts()
    assert set(final)=={(cid,m) for cid in lock["rows"] for m in CONDITIONS}
    tables={}
    for category in ("Clean","Background Textures"):
        ids=[cid for cid,r in lock["rows"].items() if r["category"]==category]
        base={cid:bool(lock["rows"][cid]["success"]) for cid in ids}
        table=dict(cases=len(ids),original=sum(base.values()))
        for arm in CONDITIONS:
            now={cid:final[cid,arm]["success"] for cid in ids}
            table[arm]=dict(success=sum(now.values()),wins=sorted(cid for cid in ids if now[cid] and not base[cid]),
                            losses=sorted(cid for cid in ids if base[cid] and not now[cid]),
                            triggered=sum(bool(final[cid,arm]["triggered"]) for cid in ids))
        tables[category]=table
    write(HERE/"live_verified.json",dict(lock=digest(LOCK),summary=tables,results=list(final.values()),
                                         protected_cases_read=0,plus_training_inputs=0,actual_new_rollouts=len(final)))
    print(tables,flush=True)


def fixture():
    ticks,shifts,capped=correction_schedule(16,32,90,70,[.04,.03])
    assert ticks[0]==16 and ticks[-1]<70 and len(shifts)==len(ticks)
    np.testing.assert_allclose(np.linalg.norm(capped),.03)
    assert 0<np.linalg.norm(shifts[0])<.03 and np.linalg.norm(shifts[-1])<.01
    assert np.isfinite(shifts).all()
    print("Matched bounded horizontal correction and fade verified",flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("freeze","run","report","fixture"))
    p.add_argument("slot",nargs="?",type=int,default=0)
    args=p.parse_args()
    if args.mode=="run":
        run(args.slot)
    else:
        {"freeze":freeze,"report":report,"fixture":fixture}[args.mode]()
