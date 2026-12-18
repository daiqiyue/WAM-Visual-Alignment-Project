"""Exploratory direct evaluation of the current-DINO conditional centre."""

from argparse import ArgumentParser
from contextlib import contextmanager
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch

from v33.common import digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v273_wrist_region_action_causality import diagnose as native
from v375_current_spatial_envelope import spatial
from v378_state_conditioned_memory import condition
from v380_multiband_state_memory import development as deploy

from . import operators, screen


BASE = screen.BASE
OUT = BASE/"development"
REGISTRY = OUT/"registry.json"
ARM = "dino_visual_residual"
EnvelopePolicy = deploy.Policy


def proof():
    report = read(BASE/"verified.json")
    design = screen.checked()
    assert report["plan"]==design["identity_sha256"] and report["optimizer_updates"]==report["plus_inputs"]==0
    assert max(report["action_ratios"][2])<=design["clean_action_limit"]
    return report,design


def artifact():
    report,_ = proof()
    path = Path(report["fit"])
    assert sha(path)==report["fit_sha256"]
    return path


class Policy(EnvelopePolicy):
    def __init__(self,runtime,arm):
        super().__init__(runtime,arm)
        plan = read(OUT/ARM/"plan.json")
        assert sha(plan["pose_bank"])==plan["pose_bank_sha256"]
        self.pose_bank = condition.load(plan["pose_bank"],"cuda")
        self.encoder = operators.Descriptor()

    @torch.no_grad()
    def action(self,current,seed):
        original = self.runtime.predict_action

        def conditioned(obs,key):
            name = obs.instruction
            row = self.pose_bank.get(name)
            elapsed,counts,edits,pose_supported,visual_supported = None,[0,0,0],0,False,False
            if row is None:
                value = original(obs,key)
            else:
                memory = native.memory(self.runtime,obs,key)
                coeff = spatial.project(memory,self.basis)
                torch.cuda.synchronize()
                start = perf_counter()
                vision = self.encoder(obs)
                torch.cuda.synchronize()
                elapsed = perf_counter()-start
                pose = torch.as_tensor(obs.proprio,device=self.basis.device,dtype=torch.float32)
                _,centre,pose_supported,visual_supported = operators.centre(row,self.bank[name],pose,vision)
                updated,counts = operators.transform(memory,self.basis,coeff,row,centre,pose_supported)
                edits = deploy.changed_views(memory,updated,self.indices)
                with patch.object(self.runtime,"predict_action",original):
                    value = native.action(self.runtime,obs,key,updated)
            if self.dest is not None and not getattr(self,"ipc_preflight_active",False):
                assert (self.dest/"canonical_start_guard.json").exists()
                receipt = dict(chunk=self.calls,policy_seed=key,edited_layer_views=edits,
                               edited_band_layer_views=counts,fit_sha256=self.fit_hash,
                               state_supported=pose_supported,visual_supported=visual_supported,
                               online_dinov2_seconds=elapsed)
                with (self.dest/"spatial_envelope_trace.jsonl").open("a") as h:
                    h.write(json.dumps(receipt)+"\n")
            return value

        with patch.object(self.runtime,"predict_action",conditioned):
            return super(EnvelopePolicy,self).action(current,seed)


def freeze(job):
    deploy.freeze(job)
    registry = read(REGISTRY)
    e = registry["arms"][ARM]
    path = Path(e["path"])
    plan = read(path)
    report,design = proof()
    plan.update(pose_bank=design["pose_bank"],pose_bank_sha256=design["pose_bank_sha256"],
                online_encoder="DINOv2 with registers base, both current views",
                exploratory_override_of_clean_feature_screen=not report["qualified"],
                observed_clean_feature_gain=report["centre_relative_gain"])
    plan["sources"].update({str(p):sha(p) for p in (Path(__file__),Path(operators.__file__),
                                                   operators.ASSET/"model.safetensors")})
    plan["identity_sha256"] = digest({k:v for k,v in plan.items() if k!="identity_sha256"})
    write(path,plan)
    e["identity_sha256"] = plan["identity_sha256"]
    registry["identity_sha256"] = digest({k:v for k,v in registry.items() if k!="identity_sha256"})
    write(REGISTRY,registry)


@contextmanager
def branch():
    with patch.multiple(deploy,BASE=BASE,OUT=OUT,ARM=ARM,REGISTRY=REGISTRY,Policy=Policy,artifact=artifact):
        with (deploy.branch(),
              patch.multiple(deploy.SHARED.screen,PLAN=screen.PLAN,checked=screen.checked),
              patch.object(deploy.SHARED,"freeze",freeze)):
            yield


def dispatch(job,review):
    slurm_done(review)
    report,_ = proof()
    source = BASE/f"GPU_{job}/completed.json"
    assert report["job"]==job and sha(source)==report["source_sha256"]
    info = BASE/"verified_action_screen.json"
    record = dict(job=job,source=str(source),source_sha256=report["source_sha256"],eligible_for_development=True,
                  exploratory=True,feature_screen_originally_passed=report["qualified"])
    if info.exists():
        assert read(info)==record
    else:
        write(info,record)
    with branch():
        deploy.SHARED.dispatch(job)


def score(arm,shard):
    import cosmos_eval_shard

    original_write = cosmos_eval_shard.write

    def timing(path,data):
        if Path(path).name=="policy_timing.json":
            data = dict(data,online_teacher=True,online_encoder="DINOv2")
        return original_write(path,data)

    with branch(),patch.object(cosmos_eval_shard,"write",timing):
        deploy.SHARED.score(arm,shard)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    methods = p.add_subparsers(dest="mode",required=True)
    ctrl = methods.add_parser("dispatch")
    ctrl.add_argument("job")
    ctrl.add_argument("review")
    worker = methods.add_parser("score")
    worker.add_argument("arm",choices=(ARM,))
    worker.add_argument("shard",type=int)
    a = p.parse_args()
    if a.mode=="dispatch":
        dispatch(a.job,a.review)
    else:
        score(a.arm,a.shard)
