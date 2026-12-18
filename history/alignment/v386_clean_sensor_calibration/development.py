"""Run sensor correction using the original v184 policy and locked development cases."""

from argparse import ArgumentParser
from contextlib import contextmanager
import json
from pathlib import Path
from unittest.mock import patch

import cv2

from v33.common import digest, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v367_clean_static_background import development as fixed
from . import filter, screen


BASE = screen.BASE
OUT = BASE/"development"
ARM = "blind_sensor_correction"
REGISTRY = OUT/"registry.json"
FREEZE = fixed.freeze
BasePolicy = fixed.prior.locked.Policy
read = screen.read


class Policy(BasePolicy):
    def __init__(self,runtime,arm):
        super().__init__(runtime,arm)
        assert arm==ARM and runtime.teacher is None
        plan = read(OUT/ARM/"plan.json")
        self.atlas_hash = plan["atlas_sha256"]
        assert sha(screen.artifact())==self.atlas_hash
        cv2.setNumThreads(1)
        self.bounds = screen.train_atlas()

    def action(self,current,seed):
        original = self.runtime.predict_action

        def corrected(obs,key):
            updated,trace = screen.modify(obs,self.bounds)
            if self.dest is not None and not getattr(self,"ipc_preflight_active",False):
                assert (self.dest/"canonical_start_guard.json").exists()
                trace = dict(chunk=self.calls,policy_seed=key,changed_external_pixels=trace["pixels"],
                             noise_score=trace["score"],active=trace["active"],atlas_sha256=self.atlas_hash)
                with (self.dest/"external_correction_trace.jsonl").open("a") as handle:
                    handle.write(json.dumps(trace)+"\n")
            return original(updated,key)

        with patch.object(self.runtime,"predict_action",corrected):
            return super().action(current,seed)


def freeze(job):
    FREEZE(job)
    registry = read(REGISTRY); entry = registry["arms"][ARM]; path = Path(entry["path"])
    plan = read(path)
    scope = (Path(__file__),Path(filter.__file__),BASE/"fit_receipt.json",BASE/"verified.json")
    plan["sources"].update({str(f):sha(f) for f in scope})
    plan["identity_sha256"] = digest({k:v for k,v in plan.items() if k!="identity_sha256"})
    write(path,plan)
    entry["identity_sha256"] = plan["identity_sha256"]
    registry["candidate_clean_minimum"] = 19
    registry["identity_sha256"] = digest({k:v for k,v in registry.items() if k!="identity_sha256"})
    write(REGISTRY,registry)


@contextmanager
def branch():
    with (patch.multiple(fixed,BASE=BASE,OUT=OUT,ARM=ARM,REGISTRY=REGISTRY,Policy=Policy,freeze=freeze),
          patch.multiple(fixed.screen,BASE=BASE,PLAN=screen.PLAN,ATLAS=screen.artifact(),checked=screen.checked)):
        yield


def dispatch(job,audit):
    slurm_done(audit)
    proof = read(BASE/"verified.json")
    source = BASE/f"GPU_{job}/completed.json"
    assert proof["job"]==job and sha(source)==proof["source_sha256"] and proof["finite"]
    decision = BASE/"verified_action_screen.json"
    assert not decision.exists()
    write(decision,dict(job=job,source=str(source),source_sha256=proof["source_sha256"],eligible_for_development=True,
                        condition="20 fixed clean trials; Plus only at >=19 successes",offline_ratio=proof["ratio"]))
    with branch():
        fixed.dispatch(job)


def score(arm,shard):
    with branch():
        fixed.score(arm,shard)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("dispatch","score")); cli.add_argument("first"); cli.add_argument("second")
    a=cli.parse_args()
    if a.mode=="dispatch":
        dispatch(a.first,a.second)
    else:
        score(a.first,int(a.second))
