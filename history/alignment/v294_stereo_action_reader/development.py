"""Direct, paired development rollouts for the prequalified stereo reader."""

from argparse import ArgumentParser
import fcntl
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

from v33.common import digest, now, sha, write
from v110_key_selected_evaluation import policy as locked_policy
from v110_key_selected_evaluation.dispatch_ood import observe, submit
from v112_fresh_head_evaluation.budget import Budget
from v121_adapter_interpolation import evaluation as reference
from v125_plus_glass_replay import production_renderer as renderer
from v133_new_visual_motion import development as runner
from v154_wrist_metric_correspondence import compact_video
from v166_clean_object_motion_readout.probe import slurm_done
from v224_pose_surface_prior import development as pairing
from v227_clean_metric_geometry.depth import read
from v246_pregrasp_target_localization import recover_and_compare as encoder
from v263_wrist_mass_preserving.attention import wrist_attention

from . import qualify

BASE = qualify.BASE
OUT = BASE/"development"
PLAN = OUT/"plan.json"
ASSETS = OUT/"private_rollouts"
ARM = "stereo_joint_target"
LOCAL_BYTES = 180_000_000
CASE_BYTES = 12_000_000
CLEAN_MINIMUM = 19
NODE = "compute-node"


class Policy(locked_policy.Policy):
    def __init__(self,runtime,arm):
        import torch
        from transformers import Dinov2WithRegistersModel

        super().__init__(runtime,arm)
        q = qualify.checked()
        assert q["identity_sha256"] == read(PLAN)["qualification_plan"]
        self.reader = qualify.JointReader(q)
        self.projection = torch.randn(768,64,generator=torch.Generator().manual_seed(24601)).cuda()/8
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            model,info = Dinov2WithRegistersModel.from_pretrained(
                str(encoder.DINO),local_files_only=True,output_loading_info=True)
        assert all(not info.get(k) for k in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs"))
        self.teacher = model.eval().requires_grad_(False).cuda()

    def action(self,current,seed):
        import torch

        frame = self.calls * self.replan_steps
        chunk = self.calls
        with torch.no_grad():
            features = encoder.teacher_grid(self.teacher,current,self.projection).cpu().numpy().astype(np.float16).astype(np.float32)
            mask, count = self.reader.action_masks(current,frame,features)
            offsets = torch.as_tensor(mask["joint_visual"],device="cuda",dtype=torch.float32)
            with wrist_attention(self.runtime,offsets) as edits:
                actions = super().action(current,seed)
        assert len(edits) == (32 if count else 0)
        if self.dest is not None and not getattr(self,"ipc_preflight_active",False):
            with (self.dest/"workspace_prior_trace.jsonl").open("a") as stream:
                stream.write(json.dumps(dict(chunk=chunk,frame=frame,cells=int(torch.count_nonzero(offsets)),
                                             common_hypotheses=count,reader_calls=len(edits)))+"\n")
        return actions


def case_budget(base,assets,**kwargs):
    return Budget(base,assets,limit=LOCAL_BYTES,per_case=CASE_BYTES,max_active=6)


def register():
    q = qualify.checked()
    gpu,cpu = (BASE/"submission.txt").read_text().splitlines()
    for job in (gpu,cpu):
        slurm_done(job)
    verified = BASE/"verified.json"
    assessment = read(verified)
    assert assessment["plan"] == q["identity_sha256"] and sha(assessment["source"]) == assessment["source_sha256"]
    assert assessment["policy_updates"] == assessment["new_scored_rollouts"] == 0
    if not assessment["passes_clean_action_screen"]:
        write(OUT/"not_run.json",dict(utc=now(),reason="fixed clean action qualification failed",source=str(verified)))
        return False
    manifest,p = reference.checked()
    old = read(pairing.ANCHOR)
    assert old["complete_protocol"] and old["protocol"] == p["identity_sha256"]
    assert [r["case_id"] for r in old["rows"]] == manifest["case_ids"]
    assert old["checkpoints"]["candidate"] == q["checkpoint"]["receipt"]["sha256"]
    fs = os.statvfs(OUT)
    assert fs.f_bavail*fs.f_frsize >= LOCAL_BYTES and fs.f_favail >= 3000
    sources = (Path(__file__),BASE/"DEVELOPMENT_CPU.sbatch",BASE/"DEVELOPMENT_GPU.sbatch",qualify.PLAN,
               Path(qualify.__file__),verified,Path(assessment["source"]),Path(q["checkpoint_plan"]),pairing.ANCHOR,
               reference.MANIFEST,renderer.CONTRACT,Path(compact_video.__file__))
    record = dict(utc=now(), arm=ARM,cases=manifest["case_ids"],protocol=p["identity_sha256"],point=q["checkpoint"],
                  qualification_plan=q["identity_sha256"],original_clean_only=True,plus_not_used_for_fit=True,
                  clean_fixture=manifest["fixtures"]["clean_t00_i07"],renderer=renderer.checked(renderer.CONTRACT)["identity_sha256"],
                  clean_minimum=CLEAN_MINIMUM,replan_steps=8,shared_writes=0,local_bound_bytes=LOCAL_BYTES,
                  sources={str(f):sha(f) for f in sources})
    record["identity_sha256"] = digest(record)
    write(PLAN,record)
    return True


def dispatch():
    OUT.mkdir(exist_ok=True)
    with (OUT/"dispatch.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not PLAN.exists() and not register():
            return
        p,protocol = runner.checked()
        f = OUT/"dispatch.json"
        state = read(f) if f.exists() else dict(jobs={})

        def commit(status):
            state.update(utc=now(),cpu_job=os.environ["SLURM_JOB_ID"],status=status)
            write(f,state)

        def check(shards):
            while True:
                for shard in shards:
                    key = str(shard)
                    if runner.proof(shard).is_file():
                        continue
                    job = state["jobs"].get(key)
                    if job is None:
                        job = submit(["--time-min=00:35:00","--nodelist="+NODE,
                                      str(BASE/"DEVELOPMENT_GPU.sbatch"),key])
                        if job:
                            state["jobs"][key] = job
                            commit("submitted")
                    else:
                        observed = observe(job)
                        if observed == ("COMPLETED","0:0"):
                            runner.audit(shard,job,p,protocol)
                            commit("audited")
                        elif observed[0] not in reference.LIVE:
                            commit("infrastructure_stop_unscored_cases_retained")
                            raise RuntimeError((shard,job,observed))
                if all(runner.proof(shard).is_file() for shard in shards):
                    return
                time.sleep(30)

        check((0,))
        clean = read(runner.proof(0))["rows"]
        assert len(clean) == 20
        if sum(r["success"] for r in clean) < CLEAN_MINIMUM:
            commit("clean_regression_confirmed_plus_not_run")
            return
        check(range(1,7))
        with patch.multiple(pairing,OUT=OUT,ASSETS=ASSETS,ARM=ARM):
            pairing.summarize(p)
        commit("all_fixed_trials_independently_verified")


def execute(shard):
    with patch.multiple(runner,BASE=BASE,OUT=OUT,PLAN=PLAN,ARM=ARM,ASSET_ROOT=ASSETS,LAST=10000,
                        EVAL_BYTES=LOCAL_BYTES,fit_plan=lambda:read(qualify.checked()["checkpoint_plan"]),Budget=case_budget):
        if shard is None:
            dispatch()
        else:
            with patch.object(locked_policy,"Policy",Policy),patch.object(renderer,"score_cases",compact_video.score_cases):
                runner.score(shard)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--shard",type=int,choices=range(7))
    execute(parser.parse_args().shard)
