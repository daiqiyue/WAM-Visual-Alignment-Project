"""Fixed development deployment for the audited clean spatial envelope."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import contextmanager
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from v33.common import digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v273_wrist_region_action_causality import diagnose as native
from v367_clean_static_background import development as shared
from v94_parallel_predictive_evaluation.full_results.audit import cluster_interval
from v94_parallel_predictive_evaluation.result_audit.audit import paired

from . import fit_and_screen as fit, spatial


BASE = fit.BASE
OUT = BASE / "development"
ARM = "current_spatial_envelope"
REGISTRY = OUT / "registry.json"
FIXED_FREEZE = shared.freeze


def artifact():
    audit = fit.read(BASE/"verified.json")
    assert audit["qualifies_clean_screen"] and audit["optimizer_updates"]==audit["new_rollouts"]==0
    p = BASE/f'GPU_{audit["job"]}/fit_completed.json'
    fit_info = fit.read(p)
    path = Path(fit_info["artifact"])
    initial=fit.checked()
    assert audit["plan"]==fit_info["plan"]==initial["identity_sha256"]
    expected={task:dict(Counter(row["role"] for row in group["episodes"]))
              for task,group in initial["groups"].items()}
    assert fit_info["coverage"]==expected
    assert fit_info["plus_inputs"]==0 and sha(path)==fit_info["sha256"]
    return path


class Policy(shared.prior.locked.Policy):
    def __init__(self,runtime,arm):
        super().__init__(runtime,arm)
        assert arm==ARM and runtime.teacher is None
        path=artifact()
        self.fit_hash=sha(path)
        assert fit.read(OUT/ARM/"plan.json")["atlas_sha256"]==self.fit_hash
        with np.load(path,allow_pickle=False) as data:
            self.bank={text:tuple(torch.as_tensor(x,device="cuda") for x in row)
                       for text,row in zip(data["instructions"],zip(data["centres"],data["scales"],data["limits"],
                                                                  strict=True),strict=True)}
        self.modes=spatial.basis("cuda")

    @torch.no_grad()
    def action(self,current,seed):
        original=self.runtime.predict_action

        def envelope(obs,key):
            row=self.bank.get(obs.instruction)
            if row is None:
                result,count=original(obs,key),0
            else:
                memory=native.memory(self.runtime,obs,key)
                memory,count=spatial.bounded(memory,self.modes,row)
                with patch.object(self.runtime,"predict_action",original):
                    result=native.action(self.runtime,obs,key,memory)
            if self.dest is not None and not getattr(self,"ipc_preflight_active",False):
                assert (self.dest/"canonical_start_guard.json").exists()
                trace=dict(chunk=self.calls,policy_seed=key,edited_layer_views=count,fit_sha256=self.fit_hash)
                with (self.dest/"spatial_envelope_trace.jsonl").open("a") as handle:
                    handle.write(json.dumps(trace)+"\n")
            return result

        with patch.object(self.runtime,"predict_action",envelope):
            return super().action(current,seed)


def freeze(job):
    FIXED_FREEZE(job)
    registry=fit.read(REGISTRY)
    entry=registry["arms"][ARM]
    path=Path(entry["path"])
    plan=fit.read(path)
    for f in (Path(__file__),Path(spatial.__file__), BASE/"verified.json"):
        plan["sources"][str(f)]=sha(f)
    plan["identity_sha256"]=digest({k:v for k,v in plan.items() if k!="identity_sha256"})
    write(path,plan)
    entry["identity_sha256"]=plan["identity_sha256"]
    registry["identity_sha256"]=digest({k:v for k,v in registry.items() if k!="identity_sha256"})
    write(REGISTRY,registry)


def summarize(registry):
    ep=shared.endpoint
    plan=fit.read(registry["arms"][ARM]["path"])
    anchor=fit.read(ep.ANCHOR)
    baseline=[dict(r,arm="v184",success=r["candidate"]) for r in anchor["rows"]]
    rows,proofs=[],{str(ep.ANCHOR):sha(ep.ANCHOR)}
    for i in range(7):
        path=OUT/ARM/f"verified_shard{i}.json"
        proof=fit.read(path)
        slurm_done(proof["job"])
        assert proof["eval_plan_sha256"]==plan["identity_sha256"]
        for r in proof["rows"]:
            trace_file=Path(r["metadata"]).with_name("spatial_envelope_trace.jsonl")
            trace=[json.loads(line) for line in trace_file.read_text().splitlines()]
            assert len(trace)==r["action_chunks"]
            assert all(x["chunk"]==j and x["policy_seed"]==r["policy_seed"]+j and
                       x["fit_sha256"]==plan["atlas_sha256"] and 0<=x["edited_layer_views"]<=16
                       for j,x in enumerate(trace))
            rows.append(dict(r,modified_chunks=sum(x["edited_layer_views"]>0 for x in trace),
                             trace_sha256=sha(trace_file)))
        proofs[str(path)]=sha(path)
    assert len(rows)==len(baseline)==140
    assert all(a[k]==b[k] for a,b in zip(rows,baseline,strict=True) for k in ep.IDENTITY)
    stats={}
    for cat,n in ep.BY_CATEGORY.items():
        data=[r for r in rows+baseline if r["category"]==cat or (cat=="OOD" and r["suite"]=="plus")]
        assert len(data)==2*n
        stats[cat]=dict(cases=n,success={k:sum(r["success"] for r in data if r["arm"]==k) for k in (ARM,"v184")},
                        paired_outcomes=paired(data,"v184",ARM),
                        task_95pp=cluster_interval(data,"v184",ARM))
    write(OUT/"paired.json",dict(utc=now(),results=stats,rows={ARM:rows,"v184":baseline},
                                sources=proofs,registry=registry["identity_sha256"],original_clean_only=True))
    print(stats,flush=True)


@contextmanager
def branch():
    with (patch.multiple(shared,BASE=BASE,OUT=OUT,ARM=ARM,REGISTRY=REGISTRY,Policy=Policy,
                         freeze=freeze,summarize=summarize),
          patch.multiple(shared.screen,BASE=BASE,PLAN=fit.PLAN,ATLAS=artifact(),checked=fit.checked)):
        yield


def dispatch(job):
    proof=fit.read(BASE/"verified.json")
    slurm_done(job)
    assert proof["job"]==job
    source=BASE/f"GPU_{job}/completed.json"
    assert sha(source)==proof["source_sha256"]
    path=BASE/"verified_action_screen.json"
    assert not path.exists()
    write(path,dict(job=job,source=str(source),source_sha256=proof["source_sha256"],
                    eligible_for_development=proof["qualifies_clean_screen"]))
    if proof["qualifies_clean_screen"]:
        with branch():
            shared.dispatch(job)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    modes=parser.add_subparsers(dest="mode",required=True)
    modes.add_parser("dispatch").add_argument("job")
    gpu=modes.add_parser("score")
    gpu.add_argument("arm")
    gpu.add_argument("shard",type=int)
    a=parser.parse_args()
    if a.mode=="dispatch":
        dispatch(a.job)
    else:
        with branch():
            shared.score(a.arm,a.shard)
