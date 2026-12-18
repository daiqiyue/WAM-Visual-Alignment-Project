"""Execute only monitored continuations whose first new decision is observable."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ..camera_geometry_gate.qualify import read,sha,write
from ..registered_continuation import experiment as registered
from ..sensor_continuation import evaluate as sensor
from .calibrate import HERE, PACKET, DETECTOR
from .clean_validate import CAL
from .eligibility import PATH as ELIGIBILITY
from .monitor import Monitor


def freeze(mode):
    from ..camera_geometry_gate import camera_closedloop as camera

    clean=read(HERE/"clean_verified.json")
    assert clean["heldout_episodes"]==70 and clean["calibration"]==sha(CAL)
    eligibility=read(ELIGIBILITY)
    assert eligibility["source"]==sha(HERE/"clean_verified.json") and eligibility["calibration"]==sha(CAL)
    _,_,_,_,actor=camera.inputs()
    task_map=Path(actor["instruction_map"])
    tasks=read(task_map)["instruction_map"]
    base=sensor.locked()
    prior=sensor.HERE/f"{mode}_verified.json"
    source,=HERE.glob(f"shadow_{mode}_CPU_*/verified.json")
    report=read(source)
    assert report["calibration"]==sha(CAL) and report["source_summary"]==sha(prior)
    assert report["plus_training_inputs"]==report["new_policy_rollouts"]==0
    already=set()
    if mode=="full":
        already=set(read(HERE/"direct_smoke_verified.json")["new"])
    inputs=[p for p in (CAL,DETECTOR,HERE/"clean_verified.json",ELIGIBILITY,HERE/"protocol.md",HERE/"eligibility_protocol.md",
                        HERE/"monitor.py",HERE/"GPU.sbatch",Path(__file__),source,prior,sensor.LOCK,task_map)]
    selected={}
    suppressed=[]
    for r in report["rows"]:
        if r["switch"] is None or r["case"] in already:
            continue
        assert r["monitor"]["early_return"] and r["switch"]%PACKET==0
        receipt=Path(r["actuated_receipt"])
        assert sha(receipt)==r["actuated_receipt_sha256"]
        audited=read(receipt)
        k=f"{tasks[audited['first']['instruction']]}/{audited['decision']['selected'][1]}"
        if k not in eligibility["eligible"]:
            suppressed.append(r["case"])
            continue
        inputs.append(receipt)
        selected[r["case"]]=r
    write(HERE/f"direct_{mode}_lock.json",dict(mode=mode,sources={str(p):sha(p) for p in inputs},
          checkpoint=base["checkpoint"], original=str(prior),shadow=str(source),run_cases=selected,
          roster=[r["case"] for r in report["rows"]],eligible_contexts=eligibility["eligible"],suppressed=suppressed,
          policy_updates=0,plus_training_inputs=0))
    print(mode,len(selected),"new direct cases",flush=True)


def contract(mode):
    lock=HERE/f"direct_{mode}_lock.json"
    plan=read(lock)
    assert plan["plus_training_inputs"]==0
    assert all(sha(Path(p))==v for p,v in plan["sources"].items())
    return lock,plan


class Guarded(sensor.Continuation):
    def __init__(self,registration,eligible):
        self.monitor_model=read(DETECTOR)
        fitted=read(CAL)["floors_m"]
        self.floors={k:fitted[k] for k in eligible}
        super().__init__(registration)

    def reset(self):
        super().reset()
        self.monitor=None
        self.switch=None
        self.check_observation=None

    def action(self,current,seed):
        step=PACKET*self.policy.calls
        pose=np.asarray(current.proprio)
        if self.monitor is not None:
            stop=self.monitor.observe(step-self.controller.entry_step,pose)
            if stop:
                self.switch=step
                self.check_observation=pose.tolist()
                self.controller.done=True
        value=super().action(current,seed)
        if self.controller is not None and self.controller.entry_step==step:
            task=self.policy.names[current.instruction]
            key=f"{task}/{self.decision['selected'][1]}"
            self.monitor=Monitor(self.controller.donor,self.floors.get(key),self.monitor_model)
            assert not self.monitor.observe(0,pose)
        return value


def run(mode):
    import torch
    from ..camera_geometry_gate import camera_closedloop as camera
    from ..scene_visual import vision

    lock,plan=contract(mode)
    assert plan["run_cases"], "No changed case needs a GPU"
    original=sensor.locked()
    previous,cases,witnesses=registered.control.reference.get_cases()
    _,_,_,_,weights=camera.inputs()
    assert weights["checkpoint"]==plan["checkpoint"]
    allocation=camera.runner.old.live_allocation()
    output=HERE/f"direct_{mode}_GPU_{allocation['JobId']}"
    output.mkdir()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    with torch.no_grad(),camera.policy_for(weights,read(camera.LOCK)["threshold"]) as policy,ExitStack() as patcher:
        transport=registered.RegistrationTransport(policy,Path(registered.locked()["bank"]),camera.runner.old.teacher_grid,vision.project)
        controller=Guarded(transport,plan["eligible_contexts"])
        patcher.enter_context(patch.object(sensor,"LOCK",lock))
        patcher.enter_context(patch.object(camera.runner.old,"teacher_grid",transport.grid))
        patcher.enter_context(patch.object(vision,"project",transport.project))
        patcher.enter_context(patch.object(policy,"action",controller.action))
        process,pipe=patcher.enter_context(camera.runner.renderer(output/"renderer",policy.ext.rt.mode))
        for cid,state in plan["run_cases"].items():
            case=cases[cid]
            ref=registered.checked_reference(camera,Path(original["cases"][cid]["reference"]),case)
            native=camera.runner.checked_arm(Path(previous["refs"][cid]["native"]),case,sha(Path(previous["prior_lock"])))
            directory=output/cid
            sensor.trial(camera,transport,controller,pipe,process,case,witnesses[cid],ref,native,directory,plan)
            assert controller.switch==state["switch"] and controller.monitor.certificate==state["monitor"]
            np.testing.assert_array_equal(controller.check_observation,state["check_observation"])
            before=Path(state["actuated_receipt"]).with_name("actions.npy")
            assert sha(before)==read(Path(state["actuated_receipt"]))["assets"]["actions.npy"]
            old=np.load(before,allow_pickle=False)
            new=np.load(directory/"actions.npy",allow_pickle=False)
            step=controller.switch
            assert len(old)>step and len(new)>step
            np.testing.assert_array_equal(old[:step],new[:step])
            write(directory/"guarded.json",dict(lock=sha(lock),rollout=sha(directory/"verified.json"),
                  original_receipt=state["actuated_receipt"],switch=step,monitor=controller.monitor.certificate,
                  fully_paired_prefix=step,actions_sha256=sha(directory/"actions.npy")))
    write(output/"completed.json",dict(lock=sha(lock),cases=list(plan["run_cases"])))


def summarize(mode):
    lock,plan=contract(mode)
    shadow={r["case"]:r for r in read(Path(plan["shadow"]))["rows"]}
    prior=read(Path(plan["original"]))
    totals=Counter()
    output=[]
    live=[]
    for r in prior["rows"]:
        cid=r["case"]
        row=shadow[cid]
        score=r["success"]
        receipt=None
        if row["switch"] is not None and cid not in plan["suppressed"]:
            proofs=list(HERE.glob(f"direct_*_GPU_*/{cid}/guarded.json"))
            receipt,=proofs
            q=read(receipt)
            assert q["switch"]==row["switch"] and q["original_receipt"]==row["actuated_receipt"]
            scored=receipt.with_name("verified.json")
            assert q["rollout"]==sha(scored)
            for name,h in read(scored)["assets"].items():
                assert sha(scored.with_name(name))==h
            score=read(scored)["success"]
            live.append(cid)
        group=r["group"]
        for key,value in (("n",1),("native_continuation",r["baseline"]),("unguarded",r["success"]),("guarded",score),
                          ("wins",score and not r["success"]),("losses",r["success"] and not score)):
            totals[group,key]+=int(value)
        output.append(dict(case=cid,group=group,base=r["baseline"],before=r["success"],after=score,
                           switch=row["switch"] if receipt else None,receipt=str(receipt) if receipt else None))
    fields=("n","native_continuation","unguarded","guarded","wins","losses")
    groups={group:{f:totals[group,f] for f in fields} for group in sorted({r["group"] for r in output})}
    write(HERE/f"direct_{mode}_verified.json",dict(lock=sha(lock),new=live,
                 groups=groups,rows=output,plus_training_inputs=0))
    print(groups,flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("operation",choices=("freeze","run","summarize"))
    p.add_argument("mode",choices=("smoke","full"))
    a=p.parse_args()
    {"freeze":freeze,"run":run,"summarize":summarize}[a.operation](a.mode)
