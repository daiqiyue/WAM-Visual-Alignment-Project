"""Run the clean-selected wrist calibration on the fixed direct evaluation."""

from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch
import os

import numpy as np

from v33.common import digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v294_stereo_action_reader import development as existing
from v305_stereo_distillation_development.evaluate import quota
from v326_native_wrist_checkpoint_mix import mix

from . import calibration


BASE=calibration.BASE
OUT=BASE/"development"
PLAN=OUT/"plan.json"
ASSETS=OUT/"private_rollouts"
ARM="calibrated_wrist_memory"
RunnerPolicy=existing.locked_policy.Policy


def register():
    jobs=dict(line.split("=") for line in (BASE/"submission.txt").read_text().splitlines())
    for j in jobs.values():
        slurm_done(j)
    evidence=BASE/"verified.json"; proof=read(evidence); lock=calibration.checked(); source=mix.checked()
    feature_run=BASE/f"GPU_{jobs['features']}/completed.json"
    assert proof["plan"]==lock["identity_sha256"] and proof["source_sha256"]==sha(feature_run)
    assert proof["no_plus_read"] and proof["optimizer_updates"]==0
    if proof["selected"] is None:
        write(OUT/"not_run.json",dict(utc=now(),reason="no predeclared calibration fraction cleared clean criteria",source=str(evidence)))
        return False
    alpha=float(proof["selected"].split("_")[1])
    assert alpha in calibration.ALPHAS and proof["scores"][proof["selected"]]["passes_clean"]
    fit=proof["artifact"]; assert sha(fit["path"])==fit["sha256"]
    manifest,protocol=existing.reference.checked(); previous=read(existing.pairing.ANCHOR)
    assert previous["complete_protocol"] and previous["protocol"]==protocol["identity_sha256"]
    assert previous["checkpoints"]["candidate"]==source["native"]["receipt"]["sha256"]
    assert [r["case_id"] for r in previous["rows"]]==manifest["case_ids"]
    private=quota(); fs=os.statvfs(BASE)
    assert existing.LOCAL_BYTES<=min(private["hard_limit_bytes"]-private["used_bytes"], fs.f_bavail*fs.f_frsize)
    assert 3000<=min(private["file_limit"]-private["files"],fs.f_favail)
    files=(Path(__file__),BASE/"DEVELOPMENT_CPU.sbatch",BASE/"DEVELOPMENT_GPU.sbatch",calibration.PLAN,mix.PLAN,
           evidence,feature_run,Path(fit["path"]),existing.reference.MANIFEST,existing.renderer.CONTRACT,existing.pairing.ANCHOR)
    p=dict(utc=now(),arm=ARM,point=source["native"],donor=source["donor"]["receipt"],calibration=fit,alpha=alpha,
           protocol=protocol["identity_sha256"],cases=manifest["case_ids"],
           clean_fixture=manifest["fixtures"]["clean_t00_i07"],
           renderer=existing.renderer.checked(existing.renderer.CONTRACT)["identity_sha256"],
           clean_minimum=19,replan_steps=8,shared_writes=0,plus_not_used_for_fit=True,
           sources={str(f):sha(f) for f in files})
    p["identity_sha256"]=digest(p);assert not PLAN.exists();write(PLAN,p)
    return True


class Policy(RunnerPolicy):
    def __init__(self,runtime,arm):
        import torch

        super().__init__(runtime,arm)
        p=read(PLAN); assert p["arm"]==arm==ARM
        artifact=p["calibration"];assert sha(artifact["path"])==artifact["sha256"]
        with np.load(artifact["path"],allow_pickle=False) as z:
            assert {k:z[k].shape for k in z.files}==dict(basis=(8,2048,128),rotation=(8,128,128),
                                                        donor_mean=(8,2048),anchor_mean=(8,2048))
            self.fit={k:torch.as_tensor(z[k],device="cuda") for k in z.files}
        self.alpha=p["alpha"]
        self.indices=torch.as_tensor(mix.WRIST["current_wrist"].copy(),device="cuda")
        with torch.no_grad():
            for name,param in runtime.model.named_parameters():
                if name in runtime.pair_trainables:
                    param.requires_grad_(True)
            self.pair=mix.PairedMemory(runtime,mix.checked())
        assert not any(p.requires_grad for p in runtime.model.parameters())

    def action(self,current,seed):
        import torch

        with torch.no_grad():
            ref,donor=calibration.read_both(self.pair,current,seed)
            a=calibration.selected(ref,self.indices)
            d=calibration.align(calibration.selected(donor,self.indices),self.fit)
            memories=calibration.replace(ref,torch.lerp(a,d,self.alpha),self.indices)
            with (patch.object(self.runtime,"action_conditioning_pass",return_value=(None,None)),
                  patch.object(self.runtime,"memories",return_value=memories)):
                return super().action(current,seed)


def execute(shard):
    from v124_future_noise_medoid import screen

    original=screen.restore

    def restore(out,plan):
        rt=original(out,plan)
        rt.pair_trainables={n for n,p in rt.model.named_parameters() if p.requires_grad}
        assert len(rt.pair_trainables)==336
        return rt

    with (patch.multiple(existing,BASE=BASE,OUT=OUT,PLAN=PLAN,ARM=ARM,ASSETS=ASSETS,register=register,Policy=Policy),
          patch.object(existing.qualify,"checked",mix.checked),patch.object(screen,"restore",restore)):
        existing.execute(shard)


if __name__=="__main__":
    q=ArgumentParser(description=__doc__);q.add_argument("--shard",type=int,choices=range(7))
    execute(q.parse_args().shard)
