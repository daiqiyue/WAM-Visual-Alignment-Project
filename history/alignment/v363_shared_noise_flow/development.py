"""Run the clean-selected flow policy directly on the fixed development cases."""

from argparse import ArgumentParser
from contextlib import contextmanager
import os
from pathlib import Path
from unittest.mock import patch

from v33.common import digest, now, sha, write
from v94_parallel_predictive_evaluation.full_results.audit import cluster_interval
from v94_parallel_predictive_evaluation.result_audit.audit import paired
from v110_key_selected_evaluation import policy as locked
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v326_native_wrist_checkpoint_mix import mix
from v331_current_spatial_edges import evaluate as endpoint

from . import screen
from .coupled import Coupled, physical


BASE=screen.BASE
OUT=BASE/"development"
REGISTRY=OUT/"registry.json"
FLOW="shared_noise_flow"
ENDPOINT_AVERAGE="final_action_average"
ARMS=(FLOW,ENDPOINT_AVERAGE)
NODES=("compute-node","compute-node","compute-node")
DONOR=mix.DONOR/"paired_eval/20000/summary.json"


def history():
    source=mix.checked()
    a=read(endpoint.ANCHOR)
    assert a["complete_protocol"]
    assert a["checkpoints"]["candidate"]==source["native"]["receipt"]["sha256"]
    b=read(DONOR)
    assert b["step"]==20000
    alternative=[dict(r,arm="v119") for r in b["rows"] if r["arm"]=="change_weighted_wrist"]
    original=[dict(r,arm="v184",success=r["candidate"]) for r in a["rows"]]
    assert len(alternative)==len(original)==140
    for r,q in zip(alternative,original,strict=True):
        assert all(r[k]==q[k] for k in endpoint.IDENTITY)
        assert r["checkpoint_sha256"]==source["donor"]["receipt"]["sha256"]
    return {"v184":original,"v119":alternative}


def freeze(audit_job):
    slurm_done(audit_job)
    design,assets=screen.checked(),mix.checked()
    result_path=BASE/"verified.json"
    result=read(result_path)
    assert result["plan"]==design["identity_sha256"] and result["no_plus_read"] and result["no_model_updates"]
    assert result["validation_windows"]==142 and result["validation_episodes"]==71
    assert result["selected"] in design["fractions"] and sha(result["source"])==result["source_sha256"]
    manifest,protocol=endpoint.REFERENCE.checked()
    assert manifest["case_ids"]==[r["case_id"] for r in history()["v184"]]
    available,fs=endpoint.quota(),os.statvfs(BASE)
    assert min(available["hard_limit_bytes"]-available["used_bytes"],fs.f_bavail*fs.f_frsize)>=len(ARMS)*endpoint.shared.hard.LOCAL_BYTES
    assert min(available["file_limit"]-available["files"],fs.f_favail)>=6000
    files=(Path(__file__),BASE/"DEVELOPMENT_CPU.sbatch",BASE/"DEVELOPMENT_GPU.sbatch",screen.PLAN,result_path,
           Path(result["source"]),endpoint.ANCHOR,DONOR,endpoint.REFERENCE.MANIFEST,endpoint.RENDERER.CONTRACT)
    registry=dict(utc=now(),arms={},protocol=protocol["identity_sha256"],candidate_clean_minimum=0,
                  direct_policy=True,development_only=True)
    for arm in ARMS:
        recipe=dict(anchor=assets["native"]["receipt"]["sha256"],donor=assets["donor"]["receipt"]["sha256"],
                    fraction=result["selected"],composition=arm,clean_selection=sha(result_path))
        p=dict(utc=now(),arm=arm,point=assets["native"],recipe=recipe,recipe_sha256=digest(recipe),
               cases=manifest["case_ids"],protocol=protocol["identity_sha256"],replan_steps=8,
               clean_fixture=manifest["fixtures"]["clean_t00_i07"],
               renderer=endpoint.RENDERER.checked(endpoint.RENDERER.CONTRACT)["identity_sha256"],
               original_clean_only=True,shared_writes=0,plus_not_used_for_fit=True,
               sources={str(f):sha(f) for f in files})
        p["identity_sha256"]=digest(p)
        dst=OUT/arm/"plan.json"
        assert not dst.exists()
        write(dst,p)
        registry["arms"][arm]=dict(path=str(dst),identity_sha256=p["identity_sha256"])
    registry["identity_sha256"]=digest(registry)
    write(REGISTRY,registry)


class Policy(locked.Policy):
    def __init__(self,runtime,arm):
        super().__init__(runtime,arm)
        assert arm in ARMS
        self.plan=read(OUT/arm/"plan.json")
        assert arm==self.plan["arm"] and self.plan["recipe_sha256"]==digest(self.plan["recipe"])
        for name,param in runtime.model.named_parameters():
            if name in runtime.pair_names:
                param.requires_grad_(True)
        self.coupled=Coupled(runtime,mix.checked())
        assert not any(p.requires_grad for p in runtime.model.parameters())

    def action(self,current,seed):
        import torch

        if self.calls==0 and self.dest is not None and not getattr(self,"ipc_preflight_active",False):
            destination=self.dest/"flow_recipe.json"
            assert not destination.exists()
            write(destination,dict(identity=self.plan["recipe_sha256"],**self.plan["recipe"]))
        def composed(obs,key):
            fraction=self.plan["recipe"]["fraction"]
            if self.plan["arm"]==FLOW:
                return self.coupled.action(obs,key,fraction)
            readings=self.coupled.observations(obs,key)
            a,b=(self.coupled.sample(obs,key,readings,x) for x in (0.,1.))
            return physical(torch.lerp(a.float(),b.float(),fraction),self.runtime.adapter.stats)
        with patch.object(self.runtime,"predict_action",composed):
            return super().action(current,seed)


@contextmanager
def evaluator(arm):
    assert arm in ARMS
    d=OUT/arm
    with patch.multiple(endpoint.RUNNER,BASE=BASE,OUT=d,PLAN=d/"plan.json",ARM=arm,
             ASSET_ROOT=d/"private_rollouts",LAST=10000,EVAL_BYTES=endpoint.shared.hard.LOCAL_BYTES,
             fit_plan=lambda:read(mix.checked()["checkpoint_plan"]),Budget=endpoint.shared.hard.case_budget):
        yield


def summarize(registry):
    references=history()
    cohort={}
    proofs={}
    recipes={}
    for arm in ARMS:
        p=read(registry["arms"][arm]["path"])
        recipes[arm]=p["recipe"]
        scored=[]
        for i in range(7):
            artifact=OUT/arm/f"verified_shard{i}.json"
            proof=read(artifact)
            slurm_done(proof["job"])
            assert proof["eval_plan_sha256"]==p["identity_sha256"]
            for r in proof["rows"]:
                recipe_file=Path(r["metadata"]).parent/"flow_recipe.json"
                observed=read(recipe_file)
                assert observed==dict(identity=p["recipe_sha256"],**p["recipe"])
                scored.append(dict(r,flow_recipe_sha256=observed["identity"]))
            proofs[str(artifact)]=sha(artifact)
        assert [r["case_id"] for r in scored]==p["cases"]
        for counts in references.values():
            assert all(r[k]==a[k] for r,a in zip(scored,counts,strict=True) for k in endpoint.IDENTITY)
        cohort[arm]=scored
    metrics={}
    raw={**cohort,**references}
    for name,n in endpoint.BY_CATEGORY.items():
        selections={a:[r for r in rows if r["category"]==name or (name=="OOD" and r["suite"]=="plus")]
                    for a,rows in raw.items()}
        assert all(len(r)==n for r in selections.values())
        contrasts={}
        for baseline in (*references,ENDPOINT_AVERAGE):
            population=selections[baseline]+selections[FLOW]
            contrasts[baseline]=dict(**paired(population,baseline,FLOW),
                                task_cluster_95pp=cluster_interval(population,baseline,FLOW))
        metrics[name]=dict(cases=n,successes={a:sum(r["success"] for r in rows) for a,rows in selections.items()},
                           contrasts=contrasts)
    out=OUT/"paired.json"
    assert not out.exists()
    write(out,dict(utc=now(),registry=registry["identity_sha256"],direct_development_only=True,
          recipes=recipes,metrics=metrics,rows=raw,sources=proofs))
    print({k:v["successes"] for k,v in metrics.items()},flush=True)


def dispatch(job):
    if not REGISTRY.exists():
        freeze(job)
    shared=endpoint.shared
    submit=shared.submit
    def relocated(args):
        assert Path(args[-3])==BASE/"GPU.sbatch" and args[-2] in ARMS
        return submit([*args[:-3],str(BASE/"DEVELOPMENT_GPU.sbatch"),*args[-2:]])
    with patch.multiple(shared,BASE=BASE,OUT=OUT,REGISTRY=REGISTRY,ARMS=ARMS,evaluator=evaluator,
                         summarize=summarize,qualified_nodes=lambda _:list(NODES),submit=relocated):
        shared.dispatch()


def score(arm,shard):
    from v124_future_noise_medoid import screen as native_screen
    original=native_screen.restore

    def restore(out,plan):
        runtime=original(out,plan)
        runtime.pair_names={name for name,param in runtime.model.named_parameters() if param.requires_grad}
        assert len(runtime.pair_names)==336
        return runtime

    with (evaluator(arm),patch.object(locked,"Policy",Policy),patch.object(native_screen,"restore",restore),
          patch.object(endpoint.RENDERER,"score_cases",endpoint.shared.hard.compact_video.score_cases)):
        endpoint.RUNNER.score(int(shard))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("history","dispatch","score"))
    p.add_argument("args",nargs="*")
    a=p.parse_args()
    if a.stage=="history":
        print({k:len(v) for k,v in history().items()},flush=True)
    else:
        {"dispatch":dispatch,"score":score}[a.stage](*a.args)
