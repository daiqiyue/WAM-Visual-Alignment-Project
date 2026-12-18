"""Direct matched control using the selected donor fraction without calibration."""

from argparse import ArgumentParser
from pathlib import Path
from time import monotonic, sleep
from unittest.mock import patch
import os

from v33.common import digest, now, sha, write
from v227_clean_metric_geometry.depth import read
from v294_stereo_action_reader import development as existing
from v305_stereo_distillation_development.evaluate import quota
from v326_native_wrist_checkpoint_mix import mix

from . import calibration, closed_loop

BASE=calibration.BASE/"raw_control"
OUT=BASE/"development"
PLAN=OUT/"plan.json"
ASSETS=OUT/"private_rollouts"
ARM="raw_wrist_memory"
CALIBRATED_PLAN=closed_loop.PLAN


def register():
    verified=calibration.BASE/"verified.json"
    score=read(verified); locked=calibration.checked()
    assert score["plan"]==locked["identity_sha256"] and score["no_plus_read"] and score["optimizer_updates"]==0
    selected=score["selected"]
    raw=f"raw_{selected.split('_')[1]}" if selected else None
    if raw is None or not score["scores"][raw]["passes_clean"]:
        write(OUT/"not_run.json",dict(utc=now(),reason="same-fraction uncalibrated control did not meet the clean gate",score=str(verified)))
        return False
    deadline=monotonic()+300
    while not CALIBRATED_PLAN.exists() and monotonic()<deadline:
        sleep(5)
    candidate=read(CALIBRATED_PLAN)
    assert candidate["identity_sha256"]==digest({k:v for k,v in candidate.items() if k!="identity_sha256"})
    assert all(sha(f)==h for f,h in candidate["sources"].items())
    assert candidate["alpha"]==float(raw.split("_")[1])
    available=quota(); fs=os.statvfs(BASE)
    assert min(available["hard_limit_bytes"]-available["used_bytes"],fs.f_bavail*fs.f_frsize)>=2*existing.LOCAL_BYTES
    assert min(available["file_limit"]-available["files"],fs.f_favail)>=6000
    files=(Path(__file__), BASE/"DEVELOPMENT_CPU.sbatch", BASE/"DEVELOPMENT_GPU.sbatch",CALIBRATED_PLAN,verified)
    out={k:v for k,v in candidate.items() if k not in ("identity_sha256","calibration","sources")}
    out.update(utc=now(),arm=ARM,feature_transform="identity",matched_calibrated_plan=candidate["identity_sha256"],
               sources={**candidate["sources"],**{str(f):sha(f) for f in files}})
    out["identity_sha256"]=digest(out); assert not PLAN.exists();write(PLAN,out)
    return True


class Policy(closed_loop.RunnerPolicy):
    def __init__(self,runtime,arm):
        import torch

        super().__init__(runtime,arm)
        lock=read(PLAN)
        assert lock["arm"]==arm==ARM and lock["feature_transform"]=="identity"
        self.alpha=lock["alpha"]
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
            a=calibration.selected(ref,self.indices);d=calibration.selected(donor,self.indices)
            modified=calibration.replace(ref,torch.lerp(a,d,self.alpha),self.indices)
            with (patch.object(self.runtime,"action_conditioning_pass",return_value=(None,None)),
                  patch.object(self.runtime,"memories",return_value=modified)):
                return super().action(current,seed)


def execute(shard):
    # Existing runner handles identical input/rendering/seed qualification.
    with patch.multiple(closed_loop,BASE=BASE,OUT=OUT,PLAN=PLAN,ASSETS=ASSETS,ARM=ARM,register=register,Policy=Policy):
        closed_loop.execute(shard)


if __name__=="__main__":
    q=ArgumentParser(description=__doc__);q.add_argument("--shard",type=int,choices=range(7))
    execute(q.parse_args().shard)
