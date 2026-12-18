"""Measure full-map stereo control against an equally shaped misplaced partner."""

from argparse import ArgumentParser
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

from v33.common import digest, now, sha, write
from v94_parallel_predictive_evaluation.full_results.audit import cluster_interval
from v94_parallel_predictive_evaluation.result_audit.audit import paired
from v110_key_selected_evaluation.dispatch_ood import observe, submit
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v294_stereo_action_reader import development as hard
from v296_soft_stereo_action import qualify as soft
from v297_renderer_recovery.run import NODES, zero_action_veto
from v299_render_hardware_probe import probe

BASE = Path(__file__).resolve().parent
OUT = BASE/"development"
REGISTRY = OUT/"registry.json"
ARMS = ("soft_joint", "soft_misplaced")
OBS = hard.runner
NATIVE_POLICY = hard.locked_policy.Policy


class Reader(soft.SoftReader):
    def __init__(self,plan,arm):
        super().__init__(plan)
        self.arm=arm

    def action_masks(self,current,frame,features):
        weights,count=super().action_masks(current,frame,features)
        if self.arm=="soft_misplaced":
            weights["joint_visual"]=weights["shifted_partner"]
        return weights,count


class Policy(hard.Policy):
    def __init__(self,runtime,arm):
        import torch
        from transformers import Dinov2WithRegistersModel

        NATIVE_POLICY.__init__(self,runtime,arm)
        q=read(soft.PLAN)
        p=read(OBS.PLAN)
        assert q["identity_sha256"]==p["qualification_plan"] and p["arm"]==arm and arm in ARMS
        self.reader=Reader(q,arm)
        self.projection=torch.randn(768,64,generator=torch.Generator().manual_seed(24601)).cuda()/8
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            teacher,info=Dinov2WithRegistersModel.from_pretrained(
                str(hard.encoder.DINO),local_files_only=True,output_loading_info=True)
        assert all(not info.get(k) for k in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs"))
        self.teacher=teacher.eval().requires_grad_(False).cuda()


@contextmanager
def evaluator(arm):
    directory=OUT/arm
    with patch.multiple(OBS,BASE=BASE,OUT=directory,PLAN=directory/"plan.json",ARM=arm,
                        ASSET_ROOT=directory/"private_rollouts",LAST=10000,EVAL_BYTES=hard.LOCAL_BYTES,
                        fit_plan=lambda:read(read(soft.PLAN)["checkpoint_plan"]),Budget=hard.case_budget):
        yield


def freeze():
    assert not REGISTRY.exists()
    gpu,cpu=(soft.BASE/"submission.txt").read_text().splitlines()
    slurm_done(gpu)
    slurm_done(cpu)
    qualification,contrasts,q,previous=map(read,(soft.BASE/"verified.json",soft.BASE/"partner_contrast.json",soft.PLAN,hard.PLAN))
    assert sha(qualification["source"])==qualification["source_sha256"]==contrasts["source_sha256"]
    assert qualification["plan"]==contrasts["plan"]==q["identity_sha256"]
    assert qualification["passes_clean_action_screen"] and contrasts["total"]==142
    assert contrasts["changed_partner_actions_soft"]>contrasts["changed_partner_actions_hard"]
    assert q["checkpoint"]==previous["point"] and q["original_clean_only"] and q["original_train_fits_unchanged"]
    assert all(sha(f)==h for f,h in q["source_sha256"].items())
    manifest,protocol=hard.reference.checked()
    assert manifest["case_ids"]==previous["cases"] and protocol["identity_sha256"]==previous["protocol"]
    fs=os.statvfs(BASE)
    assert fs.f_bavail*fs.f_frsize>=2*hard.LOCAL_BYTES and fs.f_favail>=6000
    sources=(Path(__file__),BASE/"CPU.sbatch",BASE/"GPU.sbatch",soft.PLAN,Path(soft.__file__),
             soft.BASE/"verified.json",soft.BASE/"partner_contrast.json",hard.PLAN,
             Path(hard.__file__),hard.reference.MANIFEST,hard.renderer.CONTRACT,hard.pairing.ANCHOR)
    source_hashes={str(f):sha(f) for f in sources}
    registry=dict(utc=now(),protocol=protocol["identity_sha256"],arms={},sources=source_hashes,
                  original_clean_fit_only=True,shared_writes=0,private_bound_per_arm_bytes=hard.LOCAL_BYTES,
                  candidate_clean_minimum=19)
    for arm in ARMS:
        p=dict(utc=now(),arm=arm,cases=previous["cases"],protocol=previous["protocol"],point=previous["point"],
               qualification_plan=q["identity_sha256"],clean_fixture=previous["clean_fixture"],renderer=previous["renderer"],
               replan_steps=8,original_clean_fit_only=True,plus_not_used_for_fit=True,
               shared_writes=0,sources=source_hashes)
        p["identity_sha256"]=digest(p)
        path=OUT/arm/"plan.json"
        assert not path.exists()
        write(path,p)
        registry["arms"][arm]=dict(path=str(path),identity_sha256=p["identity_sha256"])
    registry["identity_sha256"]=digest(registry)
    write(REGISTRY,registry)


def qualified_nodes(protocol):
    remaining=[NODES[0]]
    for line in (probe.BASE/"submissions.txt").read_text().splitlines():
        job,node=line.split()
        receipt=probe.BASE/f"verified_{job}.json"
        if receipt.is_file() and observe(job)==("COMPLETED","0:0"):
            r=read(receipt)
            assert r["node"]==node and r["protocol"]==protocol and r["only_canonical_zero_action"]
            assert r["source_sha256"]==sha(probe.BASE/f"GPU_{job}"/"reset/completed.json")
            remaining.append(node)
    return list(dict.fromkeys(remaining+list(NODES)))


def summarize(registry):
    results={}
    for arm in ARMS:
        with evaluator(arm),patch.multiple(hard.pairing,OUT=OBS.OUT,ASSETS=OBS.ASSET_ROOT,ARM=arm):
            hard.pairing.summarize(read(OBS.PLAN))
            path=OBS.OUT/"paired_v184.json"
            results[arm]=read(path)
    first,second=(results[a]["candidate"] for a in ARMS)
    assert len(first)==len(second)==140
    identity=("case_id","suite","category","task_index","init_state_id","policy_seed","protocol_sha256","checkpoint_sha256")
    for a,b in zip(first,second,strict=True):
        assert all(a[k]==b[k] for k in identity)
    metrics={}
    for label in ("Clean","OOD","Light Conditions","Background Textures","Sensor Noise"):
        rows=[r for r in (*first,*second) if label==r["category"] or (label=="OOD" and r["suite"]=="plus")]
        metrics[label]=dict(**paired(rows,ARMS[1],ARMS[0]), task_cluster_95pp=cluster_interval(rows,ARMS[1],ARMS[0]),
                            successes={arm:sum(r["success"] for r in rows if r["arm"]==arm) for arm in ARMS})
    write(OUT/"paired_correct_vs_misplaced.json",dict(utc=now(),registry=registry["identity_sha256"],
          original_clean_fit_only=True,metrics=metrics,arms_against_native={a:results[a]["metrics"] for a in ARMS},
          sources={a:sha(OUT/a/"paired_v184.json") for a in ARMS}))


def dispatch():
    r=read(REGISTRY)
    assert r["identity_sha256"]==digest({k:v for k,v in r.items() if k!="identity_sha256"})
    with (OUT/"dispatch.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        path=OUT/"dispatch.json"
        state=read(path) if path.is_file() else dict(registry=r["identity_sha256"],arms={
            arm:dict(jobs={},vetoed={},errors={}) for arm in ARMS})
        assert state["registry"]==r["identity_sha256"]
        configs={}
        for arm in ARMS:
            with evaluator(arm):
                p,protocol=OBS.checked()
                assert p["identity_sha256"]==r["arms"][arm]["identity_sha256"]
                configs[arm]=(p,protocol)

        def commit(label):
            state.update(utc=now(),cpu_job=os.environ["SLURM_JOB_ID"],status=label)
            write(path,state)

        def advance(arm,shard):
            key=str(shard)
            ledger=state["arms"][arm]
            p,protocol=configs[arm]
            with evaluator(arm):
                if key in ledger["errors"] or OBS.proof(shard).is_file():
                    return True
                job=ledger["jobs"].get(key)
                if job is not None:
                    observed=observe(job)
                    if observed==("COMPLETED","0:0"):
                        OBS.audit(shard,job,p,protocol)
                        commit("audited")
                        return True
                    if observed[0] in hard.reference.LIVE:
                        return False
                    try:
                        check=zero_action_veto(shard,job,p,protocol)
                    except (AssertionError,FileNotFoundError) as error:
                        ledger["errors"][key]=dict(job=job,state=list(observed),reason=str(error))
                        commit("nonrecoverable_attempt_retained")
                        return True
                    ledger["vetoed"].setdefault(key,[]).append(check)
                    del ledger["jobs"][key]
                    commit("zero_action_attempt_retained")
                excluded={entry["node"] for entry in ledger["vetoed"].get(key,[])}
                nodes=[n for n in qualified_nodes(r["protocol"]) if n not in excluded]
                if not nodes:
                    ledger["errors"][key]=dict(reason="all current nodes exhausted",nodes=sorted(excluded))
                    commit("nonrecoverable_attempt_retained")
                    return True
                node=nodes[(shard+ARMS.index(arm))%len(nodes)]
                new=submit(["--time-min=00:35:00","--nodelist="+node,str(BASE/"GPU.sbatch"),arm,key])
                if new:
                    ledger["jobs"][key]=new
                    commit("submitted")
                return False

        def wait_for(shards):
            while not all([advance(arm,shard) for shard in shards for arm in ARMS]):
                time.sleep(25)

        wait_for((0,))
        if any(ledger["errors"] for ledger in state["arms"].values()):
            raise RuntimeError("Clean infrastructure stop; all independently valid results preserved")
        clean={arm:sum(r["success"] for r in read(OUT/arm/"verified_shard0.json")["rows"]) for arm in ARMS}
        state["clean_successes"]=clean
        if clean[ARMS[0]]<r["candidate_clean_minimum"]:
            commit("candidate_clean_regression")
            return
        wait_for(range(1,7))
        if any(ledger["errors"] for ledger in state["arms"].values()):
            raise RuntimeError("Incomplete Plus; all independently valid results preserved")
        summarize(r)
        commit("all_arms_independently_verified")


def score(arm,shard):
    with (
        evaluator(arm),
        patch.object(hard.locked_policy,"Policy",Policy),
        patch.object(hard.renderer,"score_cases",hard.compact_video.score_cases),
    ):
        OBS.score(shard)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("freeze","dispatch","score"))
    cli.add_argument("arm",nargs="?",choices=ARMS)
    cli.add_argument("shard",nargs="?",type=int,choices=range(7))
    a=cli.parse_args()
    score(a.arm,a.shard) if a.stage=="score" else {"freeze":freeze,"dispatch":dispatch}[a.stage]()
