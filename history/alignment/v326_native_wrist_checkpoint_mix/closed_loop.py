"""Directly score only the clean-selected wrist-memory combination."""

from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch
import os

from v33.common import digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v294_stereo_action_reader import development as existing
from v305_stereo_distillation_development.evaluate import quota
from . import mix


BASE=mix.BASE
OUT=BASE/"development"
PLAN=OUT/"plan.json"
ASSETS=OUT/"private_rollouts"
ARM="mixed_wrist_memory"
RunnerPolicy=existing.locked_policy.Policy


def register():
    jobs=dict(line.split("=") for line in (BASE/"submission.txt").read_text().splitlines())
    for j in jobs.values():
        slurm_done(j)
    scored=BASE/"verified.json"; proof=read(scored); m=mix.checked()
    receipt=BASE/f"GPU_{jobs['features']}/completed.json"
    assert proof["plan"]==m["identity_sha256"] and proof["source_sha256"]==sha(receipt)
    assert proof["no_plus_read"] and proof["training_updates"]==0 and proof["measured_windows"]==142
    selected=proof["selected"]
    if selected is None:
        write(OUT/"not_run.json",dict(utc=now(),reason="none of the fixed wrist substitutions met the held-out clean criterion",proof=str(scored)))
        return False
    assert selected in mix.WRIST and proof["scores"][selected]["clean_eligible"]
    manifest,protocol=existing.reference.checked(); ref=read(existing.pairing.ANCHOR)
    assert ref["complete_protocol"] and ref["protocol"]==protocol["identity_sha256"]
    assert ref["checkpoints"]["candidate"]==m["native"]["receipt"]["sha256"]
    assert [r["case_id"] for r in ref["rows"]]==manifest["case_ids"]
    free=quota(); fs=os.statvfs(BASE)
    assert min(free["hard_limit_bytes"]-free["used_bytes"],fs.f_bavail*fs.f_frsize)>=existing.LOCAL_BYTES
    assert min(free["file_limit"]-free["files"],fs.f_favail)>=3000
    files=(Path(__file__),BASE/"DEVELOPMENT_CPU.sbatch",BASE/"DEVELOPMENT_GPU.sbatch",mix.PLAN,
           scored,receipt,existing.pairing.ANCHOR,existing.reference.MANIFEST,existing.renderer.CONTRACT)
    p=dict(utc=now(),arm=ARM,point=m["native"],donor=m["donor"]["receipt"],mode=selected,
           protocol=protocol["identity_sha256"],cases=manifest["case_ids"],
           clean_fixture=manifest["fixtures"]["clean_t00_i07"],
           renderer=existing.renderer.checked(existing.renderer.CONTRACT)["identity_sha256"],
           qualification=m["identity_sha256"],clean_minimum=19,replan_steps=8,shared_writes=0,
           plus_not_used_for_fit=True, sources={str(f):sha(f) for f in files})
    p["identity_sha256"]=digest(p); assert not PLAN.exists();write(PLAN,p)
    return True


class Policy(RunnerPolicy):
    def __init__(self,runtime,arm):
        import torch

        super().__init__(runtime,arm)
        p=read(PLAN); m=mix.checked()
        assert p["arm"]==arm==ARM and p["qualification"]==m["identity_sha256"]
        self.where=mix.WRIST[p["mode"]]
        with torch.no_grad():
            for n,v in runtime.model.named_parameters():
                if n in runtime.mix_parameter_names:
                    v.requires_grad_(True)
            self.checkpoints=mix.PairedMemory(runtime,m)
        assert not any(p.requires_grad for p in runtime.model.parameters())

    def action(self,current,seed):
        import torch

        c=self.checkpoints
        with torch.no_grad():
            anchor=mix.native.memory(self.runtime,current,seed)
            c.set("donor")
            try:
                donor=mix.native.memory(self.runtime,current,seed)
            finally:
                c.set("anchor")
            result=mix.native.swap(donor,anchor,self.where)
            with (patch.object(self.runtime,"action_conditioning_pass",return_value=(None,None)),
                  patch.object(self.runtime,"memories",return_value=result)):
                return super().action(current,seed)


def execute(shard):
    from v124_future_noise_medoid import screen

    underlying=screen.restore

    def restore(out,plan):
        rt=underlying(out,plan)
        rt.mix_parameter_names={n for n,p in rt.model.named_parameters() if p.requires_grad}
        assert len(rt.mix_parameter_names)==336
        return rt

    with patch.multiple(existing,BASE=BASE,OUT=OUT,PLAN=PLAN,ASSETS=ASSETS,ARM=ARM,register=register,Policy=Policy), \
         patch.object(existing.qualify,"checked",mix.checked),patch.object(screen,"restore",restore):
        existing.execute(shard)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__);p.add_argument("--shard",type=int,choices=range(7))
    execute(p.parse_args().shard)
