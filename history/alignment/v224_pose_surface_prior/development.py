"""Directly compare the frozen pose-gated wrist intervention with its unchanged checkpoint."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
from unittest.mock import patch

from v33.common import ROOT, SHARED, digest, now, sha, write
from v94_parallel_predictive_evaluation.full_results.audit import cluster_interval
from v94_parallel_predictive_evaluation.result_audit.audit import paired
from v110_key_selected_evaluation import policy as locked_policy
from v110_key_selected_evaluation.dispatch_ood import observe
from v111_scratch_multilayer_head.common import storage_snapshot_lock
from v112_fresh_head_evaluation.budget import used_bytes
from v121_adapter_interpolation import evaluation as reference
from v125_plus_glass_replay import production_renderer as renderer
from v133_new_visual_motion import development as runner
from v154_wrist_metric_correspondence import compact_video
from v154_wrist_metric_correspondence.storage import EVAL_BYTES, TRAIN_BYTES
from v166_clean_object_motion_readout.probe import slurm_done
from v173_full_motion_alignment.development import scoped_budget
from v216_contact_direct import production as contact
from v217_visual_proprio_reliability import probe as parent
from v217_visual_proprio_reliability.static_work_surface_multi_reader import replace_all_values

from .fit import BASE, read
from .policy import prior_from_receipt


OUT=BASE/"development"
PLAN=OUT/"plan.json"
ASSETS=SHARED/"assets/cosmos_visual_alignment/v224_pose_surface_prior/evaluation"
ARM="current_pose_wrist_workspace"
STEP=10000
ANCHOR=contact.PARENT_EVAL


class Policy(locked_policy.Policy):
    def __init__(self,runtime,arm):
        super().__init__(runtime,arm)
        self.prior,_=prior_from_receipt()

    def action(self,current,seed):
        device=next(self.runtime.model.action_model.parameters()).device
        mask=self.prior.current_mask(current,device)
        previous=self.calls
        if mask is None:
            result=super().action(current,seed)
            count=0
            edited=[]
        else:
            with replace_all_values(self.runtime,mask) as edited:
                result=super().action(current,seed)
            count=int(mask.sum())
        if self.dest is not None and not getattr(self,"ipc_preflight_active",False):
            with (self.dest/"workspace_prior_trace.jsonl").open("a") as stream:
                stream.write(json.dumps(dict(chunk=previous,cells=count,changed_projection_elements=edited))+"\n")
        return result


def fit_plan():
    return read(parent.checked()["anchor_plan"])


def commit_plan():
    launch=read(BASE/"direct_submission.json")
    checked=read(BASE/"validation_submission.json")
    assert launch["job"]==os.environ["SLURM_JOB_ID"] and launch["clean_validation_job"]==checked["job"]
    assert all(sha(f)==h for f,h in launch["sources"].items())
    slurm_done(checked["job"])
    qualification=BASE/f"GPU_{checked['job']}"/"completed.json"
    held=read(qualification)
    assert held["only_clean_validation"] and held["train_or_checkpoint_updates"]==held["scored_rollouts"]==0
    assert len(held["rows"])==142 and held["job"]==checked["job"]
    exact=contact.OUT/"GPU_7214347_matched_native/initial.json"
    native=read(exact)["action_windows"]
    assert [dict(key=r["key"],mae=r["native"][0],first_four=r["native"][1]) for r in held["rows"]]==native
    if not held["candidate_supported"]:
        write(OUT/"not_run.json",dict(utc=now(),reason="prelocked_clean_action_qualification",source=str(qualification),
                                       recorded_rollouts=0,validation=held["mean_full_and_first_four_mae"]))
        return False
    anchor=parent.checked()
    point=anchor["checkpoint"]
    assert point["step"]==STEP and point["full_restore_exact"] and point["receipt"]["sha256"]==held["fixture"]
    manifest,protocol=reference.checked()
    archived=read(ANCHOR)
    assert archived["complete_protocol"] and archived["protocol"]==protocol["identity_sha256"]
    assert archived["checkpoints"]["candidate"]==point["receipt"]["sha256"]
    assert [r["case_id"] for r in archived["rows"]]==manifest["case_ids"]
    with storage_snapshot_lock():
        capacity=contact.room()
        reserves={}
        for folder in ("v221_surface_consistency","v223_all_reader_surface"):
            root=ASSETS.parent.parent/folder
            reserves[folder]=sum(max(0,limit-used_bytes(root/part)) for part,limit in (("training",TRAIN_BYTES),("evaluation",EVAL_BYTES)))
        forecast=capacity["projected_bytes"]+sum(reserves.values())+max(0,EVAL_BYTES-used_bytes(ASSETS))
        write(OUT/"capacity.json",dict(utc=now(),forecast=forecast,cap=capacity["limit"],prior_branch_reserves=reserves, measured=capacity))
        assert capacity["admitted"] and forecast<=capacity["limit"]
        inputs=(*map(Path,launch["sources"]),qualification,exact,parent.PLAN,ANCHOR,reference.MANIFEST,renderer.CONTRACT)
        p=dict(utc=now(),cases=manifest["case_ids"],protocol=protocol["identity_sha256"],point=point,
               clean_fixture=manifest["fixtures"]["clean_t00_i07"],renderer=renderer.checked(renderer.CONTRACT)["identity_sha256"],
               unchanged_native_checkpoint=True,original_clean_only=True,no_privileged_policy_inputs=True,
               sources={str(f):sha(f) for f in inputs})
        p["identity_sha256"]=digest(p)
        write(PLAN,p)
    return True


def summarize(p):
    archived=read(ANCHOR)
    original=[dict(r,arm="v184_10k",success=r["candidate"]) for r in archived["rows"]]
    evidence=[OUT/f"verified_shard{i}.json" for i in range(7)]
    new=[]
    usage={}
    for path in evidence:
        fixed=read(path)
        assert observe(fixed["job"])==("COMPLETED","0:0") and fixed["eval_plan_sha256"]==p["identity_sha256"]
        for row in fixed["rows"]:
            evidence_path=ASSETS/"rollouts"/row["suite"]/row["case_id"]/"workspace_prior_trace.jsonl"
            policy_trace=[json.loads(line) for line in evidence_path.read_text().splitlines()]
            assert [r["chunk"] for r in policy_trace]==list(range((row["steps"]+7)//8))
            usage[row["case_id"]]=dict(chunks=len(policy_trace),active=sum(r["cells"]>0 for r in policy_trace))
            new.append(row)
    for old,fresh in zip(original,new,strict=True):
        assert all(old[k]==fresh[k] for k in ("case_id","protocol_sha256","task_index","suite","category","init_state_id","policy_seed"))
    metrics={}
    for label in ("Clean","OOD","Light Conditions","Background Textures","Sensor Noise"):
        scope=[r for r in (*original,*new) if label==r["category"] or (label=="OOD" and r["suite"]=="plus")]
        metrics[label]=dict(**paired(scope,"v184_10k",ARM), task_cluster_95pp=cluster_interval(scope,"v184_10k",ARM),
                            successes={arm:sum(r["success"] for r in scope if r["arm"]==arm) for arm in ("v184_10k",ARM)})
    write(OUT/"paired_v184.json",dict(utc=now(),metrics=metrics,reference=original,candidate=new,usage=usage,
                                         source_sha256={str(f):sha(f) for f in (*evidence,ANCHOR)}))


def execute(shard):
    if shard is None:
        OUT.mkdir(exist_ok=True)
        if not PLAN.exists() and not commit_plan():
            return
    with patch.multiple(runner,BASE=BASE,OUT=OUT,PLAN=PLAN,ARM=ARM,ASSET_ROOT=ASSETS,LAST=STEP,EVAL_BYTES=EVAL_BYTES,
                        fit_plan=fit_plan,NODES=("compute-node",),Budget=scoped_budget,summarize=summarize):
        if shard is None:
            runner.dispatch()
            assert (OUT/"paired_v184.json").is_file()
        else:
            with patch.object(locked_policy,"Policy",Policy),patch.object(renderer,"score_cases",compact_video.score_cases):
                runner.score(shard)


if __name__=="__main__":
    args=ArgumentParser(description=__doc__)
    args.add_argument("--shard",type=int,choices=range(7))
    execute(args.parse_args().shard)
