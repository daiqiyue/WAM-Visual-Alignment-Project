"""Preserve scored triplets, then anchor each remaining case before any policy action."""

from argparse import ArgumentParser
from contextlib import nullcontext
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
import importlib
import multiprocessing as mp
import os
import shutil

import numpy as np
import torch

from v33.common import digest, now, sha, write
from v110_key_selected_evaluation.dispatch_ood import observe

from . import paired_coc as base
from .paired_coc_readback import verify
from .paired_recovery import ROOT as PREVIOUS, WeightDigest


ROOT = base.BASE / "paired_anchored"
PLAN = ROOT / "plan.json"


class AnchorCaptured(BaseException):
    pass


def inputs(current, state):
    return dict(image_sha256=base.array_hash(current.image),wrist_sha256=base.array_hash(current.wrist_image),
                proprio_sha256=base.array_hash(current.proprio),instruction=current.instruction,
                post_warmup_simulator_state_sha256=base.array_hash(state))


def render(pipe, suite, folder, mode, contract):
    module, entry = ("run_diagnostic","rollout") if suite=="clean" else ("evaluate_plus","run")
    target = importlib.import_module(module)
    original = getattr(target,entry)

    def intercept(proxy, spec, destination, **kwargs):
        destination=Path(destination)
        if not destination.name.startswith("anchor_v3_"):
            return original(proxy,spec,destination,**kwargs)
        kwargs["record_video"]=False
        def capture(current, seed):
            assert seed==7
            state=np.load(destination/"initial_sim_state.npy",allow_pickle=False)
            write(destination/"observation.json",inputs(current,state))
            raise AnchorCaptured()
        try:
            with patch.object(proxy,"action",capture):
                original(proxy,spec,destination,**kwargs)
        except AnchorCaptured:
            assert np.load(destination/"actions.npy",allow_pickle=False).size==0
            return dict(status="zero_policy_action_anchor",steps=0)
        raise AssertionError("The renderer did not stop at the initial observation")

    with patch.object(target,entry,intercept):
        base.render_compact(pipe,suite,folder,mode,contract)


def anchor(parent, case, physical, old_reference):
    history=[]
    raw=[]
    for _ in range(2):
        with TemporaryDirectory(prefix="anchor_v3_") as temp:
            path=Path(temp)
            parent.send(("trial",case["spec"],temp))
            assert parent.poll(180), "Renderer did not return a zero-action observation"
            message,result=parent.recv()
            assert message=="result" and result==dict(status="zero_policy_action_anchor",steps=0), (message,result)
            values=np.load(path/"initial_sim_state.npy",allow_pickle=False)
            assert values.shape==physical.shape and np.isfinite(values).all()
            state=base.read(path/"observation.json")
            assert state["post_warmup_simulator_state_sha256"]==base.array_hash(values)
            raw_init=base.read(path/"raw_initial_state_guard.json")
            assert raw_init["passed"] and raw_init["canonical_float64_sha256"]==old_reference["raw_initial_state_sha256"]
            raw.append(raw_init["canonical_float64_sha256"])
            reference=base.read(case["canonical_start_reference"])
            assert state["proprio_sha256"]==reference["proprio_sha256"] and state["instruction"]==reference["instruction"]
            residual=float(np.abs(values-physical).max())
            assert residual<=base.MAX_REFERENCE_STATE_DELTA
            history.append(dict(actual=state,numerical_residual=residual,
                                historical_camera_exact={key:state[key]==reference[key] for key in ("image_sha256","wrist_sha256")}))
    assert history[0]==history[1], (case["case_id"],history)
    return dict(anchor=history[0],repetitions=2,policy_actions=0,raw_initial_sha256=raw[0])


class AnchoredPolicy(base.Policy):
    def action(self,current,seed):
        if self.calls==0:
            physical=np.load(self.dest/"initial_sim_state.npy",allow_pickle=False)
            actual=inputs(current,physical)
            evidence=self.common[self.case["case_id"]]
            peer=evidence["anchor"]["actual"]
            raw=base.read(self.dest/"raw_initial_state_guard.json")
            assert raw["passed"] and raw["canonical_float64_sha256"]==evidence["raw_initial_sha256"]
            matched=actual==peer
            write(self.dest/"canonical_start_guard.json",dict(passed=matched,actual=actual,paired_actual=peer,
                  numerical_residual=evidence["anchor"]["numerical_residual"],separate_same_node_anchor=evidence))
            assert matched,(self.case["case_id"],self.arm,actual,peer)
        values=base.NativePolicy.action(self,current,seed)
        if self.reader is not None:
            self.projected_blocks+=int(self.reader.last["executed"])
        if self.arm=="gripper_filter":
            fixed=base.filter_chunk(values,self.previous)
            self.previous=fixed[-1,6]
            self.edited+=int(np.count_nonzero(fixed[:,6]!=values[:,6]))
            return fixed
        return values


def freeze():
    assert not PLAN.exists()
    old=base.read(base.PLAN)
    previous=base.read(PREVIOUS/"paired_coc_dispatch.json")
    raw={}
    for case, item in old["archived_initial_states"].items():
        path=Path(item["path"]).with_name("raw_initial_state_guard.json")
        guard=base.read(path)
        assert guard["passed"]
        raw[case]=dict(raw_initial_state_sha256=guard["canonical_float64_sha256"],source=str(path),sha256=sha(path))
    files=(Path(__file__),ROOT/"EVAL_GPU.sbatch",base.PLAN,PREVIOUS/"paired_coc_dispatch.json",
           base.BASE/"paired_coc_readback.py",base.BASE/"paired_recovery.py")
    new=dict(old,utc=now(),original_plan=old["identity_sha256"],same_case_camera_repeated_zero_action_anchors=2,
             both_cameras_and_proprio_exact_to_archive=False,archived_official_raw_initials=raw,previous_jobs=previous,
             version="COC case-local anchor after cross-hardware RGB difference",sources={str(p):sha(p) for p in files})
    del new["identity_sha256"]
    new["identity_sha256"]=digest(new)
    write(PLAN,new)
    print(PLAN,new["identity_sha256"],flush=True)


def checked():
    p=base.read(PLAN)
    assert digest({k:v for k,v in p.items() if k!="identity_sha256"})==p["identity_sha256"]
    assert all(sha(f)==h for f,h in p["sources"].items())
    old=base.read(base.PLAN)
    assert old["identity_sha256"]==p["original_plan"] and all(sha(f)==h for f,h in old["sources"].items())
    return p,old


def archived_triplets(shard,p,old):
    job=p["previous_jobs"]["shards"][str(shard)]
    terminal=observe(job)
    assert terminal[0] in ("COMPLETED","FAILED","CANCELLED","TIMEOUT","NODE_FAIL","OUT_OF_MEMORY"),terminal
    folder=PREVIOUS/f"PAIRED_{job}"
    report=folder/("completed.json" if terminal==("COMPLETED","0:0") else "progress.json")
    if not report.exists():
        assert terminal!=("COMPLETED","0:0")
        return [],job
    source=base.read(report)
    assert source["job"]==job and source["plan"]==old["identity_sha256"]
    grouped={}
    for r in source["rows"]:
        group=grouped.setdefault(r["case"],{})
        assert r["arm"] not in group
        group[r["arm"]]=r
    kept=[]
    for group in grouped.values():
        if set(group)==set(base.ARMS):
            starts=[r["state"] for r in group.values()]
            assert all(state==starts[0] for state in starts)
            for r in group.values():
                verify(r,old)
                kept.append(dict(r,previous_rollout_job=job,trial_protocol=old["identity_sha256"]))
    return kept,job


def score(shard):
    gpu=base.allocation(torch)
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    p,old=checked()
    job=os.environ["SLURM_JOB_ID"]
    out=ROOT/f"GPU_{job}";out.mkdir()
    kept,prior_job=archived_triplets(shard,p,old)
    selected=[c for c in p["full_cases"][20*shard:20*(shard+1)] if c not in p["smoke_cases"]]
    already={r["case"] for r in kept}
    assert already<=set(selected)
    todo=[c for c in selected if c not in already]
    report=dict(job=job,plan=p["identity_sha256"],device=gpu,original_job=prior_job,shard=shard,
                shared_writes=0,training_updates=0,rows=kept)
    if not todo:
        write(out/"completed.json",report)
        return
    _,protocol=base.evaluation.checked()
    assert protocol["identity_sha256"]==p["historical_protocol"]
    cases={c["case_id"]:c for c in protocol["cases"]}
    prior=base.probe.checked();point=prior["checkpoint"]
    assert point["step"]==10000 and point["receipt"]["sha256"]==p["checkpoint"]
    runtime=base.runtime_source.restore(out/"runtime",base.runtime_source.checked())
    assert base.load(point["receipt"],runtime,base.read(prior["anchor_plan"]))["step"]==10000
    check=WeightDigest();assert check(runtime.model)==point["fingerprint"] and runtime.teacher is None
    runtime.model.eval().requires_grad_(False)
    projector=base.project.load(p["fit_path"],"cuda")
    context=mp.get_context("spawn")
    for suite in dict.fromkeys(cases[cid]["suite"] for cid in todo):
        parent,child=context.Pipe()
        worker=context.Process(target=render,args=(child,suite,str(out/f"renderer_{suite}"),runtime.mode,str(base.CONTRACT)))
        worker.start();child.close()
        try:
            for cid in (c for c in todo if cases[c]["suite"]==suite):
                case=cases[cid]
                initial=p["archived_initial_states"][cid];raw=p["archived_official_raw_initials"][cid]
                assert sha(initial["path"])==initial["sha256"] and sha(raw["source"])==raw["sha256"]
                physical=np.load(initial["path"],allow_pickle=False)
                expected=anchor(parent,case,physical,raw)
                write(out/"anchors"/f"{cid}.json",expected)
                for arm in base.ARMS:
                    model=dict(arm=arm,sha256=p["checkpoint"],step=10000)
                    dest=out/"cases"/cid/arm;dest.mkdir(parents=True)
                    reader=base.project.Readout(runtime,projector) if arm=="visual_projection" else None
                    policy=AnchoredPolicy(runtime,arm,case,physical,{cid:expected},reader)
                    with TemporaryDirectory(prefix="coc_anchored_trial_") as temp:
                        local=Path(temp);policy.dest=local
                        write(local/"trial_contract.json",dict(arm=arm,case_id=cid,spec=case["spec"],
                              checkpoint_sha256=p["checkpoint"],protocol_sha256=p["identity_sha256"]))
                        try:
                            with (patch.object(runtime,"memories",reader) if reader else nullcontext()):
                                result=base.run_trial(policy,worker,parent,case["spec"],local)
                            base.validate_result(local,result,case,model,p)
                        finally:
                            for path in local.iterdir():
                                if path.is_file() and path.suffix in (".json",".jsonl",".npy"):
                                    shutil.copyfile(path,dest/path.name)
                    row=dict(case=cid,arm=arm,suite=suite,category=case["category"],success=result["success"],steps=result["steps"],
                             state=expected["anchor"]["actual"],trial_protocol=p["identity_sha256"],
                             projected_blocks=policy.projected_blocks,gripper_commands_changed=policy.edited,
                             metadata_sha256=sha(dest/"metadata.json"),actions_sha256=sha(dest/"actions.npy"),path=str(dest))
                    report["rows"].append(row)
                    write(out/"progress.json",report)
                    print("ANCHORED_PAIRED",cid,arm,result["success"],result["steps"],flush=True)
        finally:
            base.stop_renderer(worker,parent)
        assert worker.exitcode==0
    assert check(runtime.model)==point["fingerprint"]
    assert len(report["rows"])==len(selected)*len(base.ARMS)
    write(out/"completed.json",report)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--freeze",action="store_true")
    group.add_argument("--shard",type=int,choices=range(7))
    args=parser.parse_args()
    freeze() if args.freeze else score(args.shard)
