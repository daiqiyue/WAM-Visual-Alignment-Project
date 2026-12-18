"""Direct clean and LIBERO-Plus evaluation for the fixed DINO wrist bias."""

from argparse import ArgumentParser
import json
import os
from unittest.mock import patch

import numpy as np

from v33.common import SHARED, digest, now, sha, write
from v110_key_selected_evaluation import policy as locked
from v111_scratch_multilayer_head.common import storage_snapshot_lock
from v112_fresh_head_evaluation.budget import used_bytes
from v121_adapter_interpolation import evaluation as reference
from v125_plus_glass_replay import production_renderer as renderer
from v154_wrist_metric_correspondence.storage import EVAL_BYTES, TRAIN_BYTES
from v166_clean_object_motion_readout.probe import slurm_done
from v216_contact_direct import production as contact
from v224_pose_surface_prior import development as common
from v227_clean_metric_geometry.depth import read
from v246_pregrasp_target_localization import recover_and_compare as encoder
from v248_wrist_target_residual import production as running
from . import probe
from .bias import offsets, wrist_bias


BASE = probe.BASE
OUT = BASE/"development"
PLAN = OUT/"plan.json"
ARM = "dino_wrist_action_bias"
ASSETS = SHARED/"assets/cosmos_visual_alignment"/BASE.name/"evaluation"
ORIGINAL_CONTACT_ROOM = contact.room


def capacity():
    # Downstream legacy modules may initialize COMMON_CAPACITY on first import.
    # Resolve their nested reserves against the original scanner, not this wrapper.
    with patch.object(contact,"room",ORIGINAL_CONTACT_ROOM):
        state = running.capacity()
    reserve = sum(max(0,limit-used_bytes(running.ASSETS/name)) for name,limit in (("training",TRAIN_BYTES),("evaluation",EVAL_BYTES)))
    state["v248_remaining_bytes"]=reserve
    state["projected_bytes"]+=reserve
    state["admitted"] = state["admitted"] and state["projected_bytes"]<=state["limit"]
    return state


class Policy(locked.Policy):
    def __init__(self, runtime, arm):
        import torch
        from transformers import Dinov2WithRegistersModel

        super().__init__(runtime,arm)
        p = probe.checked()
        assert p["checkpoint"]["receipt"]["sha256"]==read(PLAN)["point"]["receipt"]["sha256"]
        self.fit=tuple(np.asarray(x) for x in p["teacher_readout"])
        self.scale=p["training_scale"]
        self.project=torch.randn(768,64,generator=torch.Generator().manual_seed(24601)).cuda()/8
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            model,report=Dinov2WithRegistersModel.from_pretrained(str(encoder.DINO),local_files_only=True,output_loading_info=True)
        assert all(not report.get(k) for k in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs"))
        self.teacher=model.eval().requires_grad_(False).cuda()

    def action(self,current,seed):
        import torch

        previous=self.calls
        with torch.no_grad():
            signal=probe.score_map(self.teacher,current,self.project,self.fit)
            mask=offsets(torch.as_tensor(signal,device="cuda",dtype=torch.float32),self.scale)
            with wrist_bias(self.runtime,mask) as edited:
                result=super().action(current,seed)
        if self.dest is not None and not getattr(self,"ipc_preflight_active",False):
            with (self.dest/"workspace_prior_trace.jsonl").open("a") as stream:
                stream.write(json.dumps(dict(chunk=previous,cells=int(torch.count_nonzero(mask)),
                                              reader_calls=len(edited),offset_span=float(mask.max()-mask.min())))+"\n")
        return result


def commit_plan():
    p = probe.checked()
    alloc = dict(line.split("=") for line in (BASE/"submission.txt").read_text().splitlines())
    slurm_done(alloc["gpu"])
    slurm_done(alloc["cpu"])
    eligibility = BASE/"verified.json"
    qualification=read(eligibility)
    gpu_file=BASE/f"GPU_{alloc['gpu']}"/"completed.json"
    assert qualification["plan"]==p["identity_sha256"] and sha(gpu_file)==qualification["source"]
    assert qualification["heldout_episodes"]==71 and qualification["scored_rollouts"]==0
    if not qualification["clean_action_screen_passed"]:
        write(OUT/"not_run.json",dict(utc=now(),reason="original clean action error exceeds fixed comparison",score=qualification))
        return False
    assert qualification["results"]["dino"]["changed_at_least_1e_3"]>0
    manifest,protocol=reference.checked()
    anchor=read(common.ANCHOR)
    point=p["checkpoint"]
    assert anchor["complete_protocol"] and [v["case_id"] for v in anchor["rows"]]==manifest["case_ids"]
    assert anchor["checkpoints"]["candidate"]==point["receipt"]["sha256"] and point["full_restore_exact"]
    assert anchor["protocol"]==protocol["identity_sha256"]
    with storage_snapshot_lock():
        cap=capacity()
        reserved=max(0,EVAL_BYTES-used_bytes(ASSETS))
        total=cap["projected_bytes"]+reserved
        write(OUT/"capacity.json",dict(utc=now(),reserved=reserved,forecast=total,cap=cap["limit"],baseline=cap))
        assert cap["admitted"] and total<=cap["limit"]
        sources=(probe.PLAN,probe.BASE/"bias.py",probe.BASE/"probe.py",BASE/"development.py",
                 BASE/"DEVELOPMENT_CPU.sbatch",BASE/"DEVELOPMENT_GPU.sbatch",eligibility,gpu_file,
                 common.ANCHOR,reference.MANIFEST,renderer.CONTRACT,p["checkpoint_plan"])
        trial=dict(utc=now(),arm=ARM,case_selection="original fixed exposed development cohort",no_privileged_inputs=True,
                   cases=manifest["case_ids"],protocol=protocol["identity_sha256"],point=point,
                   clean_fixture=manifest["fixtures"]["clean_t00_i07"],renderer=renderer.checked(renderer.CONTRACT)["identity_sha256"],
                   original_clean_only=True,checkpoint_and_attention_settings_fixed=True,
                   sources={str(f):sha(f) for f in sources})
        trial["identity_sha256"]=digest(trial)
        write(PLAN,trial)
    return True


def execute(shard):
    with patch.multiple(common,BASE=BASE,OUT=OUT,PLAN=PLAN,ASSETS=ASSETS,ARM=ARM,Policy=Policy,
                        commit_plan=commit_plan), patch.object(contact,"room",capacity):
        common.execute(shard)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--shard",type=int,choices=range(7))
    execute(p.parse_args().shard)
