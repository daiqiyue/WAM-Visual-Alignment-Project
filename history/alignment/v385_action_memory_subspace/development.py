"""Score each frozen joint subspace in the native clean and Plus evaluation."""

from argparse import ArgumentParser
from contextlib import contextmanager
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from v33.common import digest, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v273_wrist_region_action_causality import diagnose as native
from v375_current_spatial_envelope import development as core, spatial
from v378_state_conditioned_memory import condition
from v380_multiband_state_memory import development as matching

from . import operators, screen


BASE = screen.BASE
FREEZE = core.freeze
BasePolicy = core.shared.prior.locked.Policy


def root(arm):
    assert arm in screen.METHODS
    return BASE / arm


def fitted(arm):
    proof = read(BASE / "verified.json")
    assert proof["plan"]==screen.checked()["identity_sha256"]
    assert proof["plus_inputs"]==proof["optimizer_updates"]==0
    assert sha(proof["fit_receipt"])==proof["fit_sha256"]
    receipt = read(proof["fit_receipt"])
    files = receipt["assets"][arm]
    assert all(sha(path)==stamp for path,stamp in files.items())
    direction, bounds = map(Path,files)
    return direction,bounds,proof


class Policy(BasePolicy):
    def __init__(self,runtime,arm):
        super().__init__(runtime,arm)
        assert runtime.teacher is None
        self.arm = arm
        direction,bounds,_ = fitted(arm)
        plan = read(root(arm)/"development"/arm/"plan.json")
        self.fit_hash = sha(bounds)
        assert plan["atlas_sha256"]==self.fit_hash and plan["axis_sha256"]==sha(direction)
        self.axes = screen.expand(np.load(direction,allow_pickle=False),"cuda")
        self.bounds = condition.load(bounds,"cuda")
        self.indices = spatial.POSITIONS.cuda().reshape(-1)

    @torch.no_grad()
    def action(self,current,seed):
        original = self.runtime.predict_action

        def aligned(obs,key):
            task = obs.instruction
            evidence, edits = dict(support=False,changed=False),0
            if task not in self.bounds:
                value = original(obs,key)
            else:
                raw = native.memory(self.runtime,obs,key)
                corrected,evidence = screen.policy_memory(raw,obs,self.indices,self.axes,self.bounds[task])
                edits = matching.changed_views(raw,corrected,self.indices)
                with patch.object(self.runtime,"predict_action",original):
                    value = native.action(self.runtime,obs,key,corrected)
            if self.dest is not None and not getattr(self,"ipc_preflight_active",False):
                assert (self.dest/"canonical_start_guard.json").exists()
                trace = dict(chunk=self.calls,policy_seed=key,fit_sha256=self.fit_hash,
                             edited_layer_views=edits,state_supported=evidence["support"],active_joint=evidence["changed"])
                with (self.dest/"spatial_envelope_trace.jsonl").open("a") as handle:
                    handle.write(json.dumps(trace)+"\n")
            return value

        with patch.object(self.runtime,"predict_action",aligned):
            return super().action(current,seed)


def freeze(job,arm):
    FREEZE(job)
    registry_path = root(arm)/"development/registry.json"
    registry = read(registry_path)
    entry = registry["arms"][arm]; path = Path(entry["path"])
    plan = read(path)
    basis,_,_ = fitted(arm)
    plan["axis_sha256"] = sha(basis)
    scope = (basis,Path(__file__),Path(operators.__file__),BASE/"verified.json")
    plan["sources"].update({str(f):sha(f) for f in scope})
    plan["identity_sha256"] = digest({k:v for k,v in plan.items() if k != "identity_sha256"})
    write(path,plan)
    entry["identity_sha256"] = plan["identity_sha256"]
    registry["candidate_clean_minimum"] = 19
    registry["identity_sha256"] = digest({k:v for k,v in registry.items() if k != "identity_sha256"})
    write(registry_path,registry)


@contextmanager
def deployment(arm):
    base = root(arm); out = base / "development"
    with patch.multiple(core,BASE=base,OUT=out,ARM=arm,REGISTRY=out/"registry.json",Policy=Policy,
                        artifact=lambda:fitted(arm)[1],freeze=lambda job:freeze(job,arm)):
        with core.branch(),patch.multiple(core.shared.screen,PLAN=screen.PLAN,checked=screen.checked):
            yield


def dispatch(arm,job,audit):
    slurm_done(audit)
    _,_,proof = fitted(arm)
    source = BASE/f"GPU_{job}/completed.json"
    assert job==proof["job"] and sha(source)==proof["source_sha256"]
    assert all(np.isfinite(row["errors"]).all() for row in proof["methods"].values())
    base = root(arm); base.mkdir(exist_ok=True)
    for file in ("DEVELOPMENT_GPU.sbatch","DEVELOPMENT_CPU.sbatch","verified.json"):
        link = base/file
        if not link.exists():
            link.symlink_to(BASE/file)
        assert link.resolve()==BASE/file
    decision = base/"verified_action_screen.json"
    assert not decision.exists()
    write(decision,dict(job=job,source=str(source),source_sha256=proof["source_sha256"],eligible_for_development=True,
                        gate="score all fixed clean; Plus requires 19/20 actual clean successes",
                        recorded_clean_action_reference_ratio=proof["methods"][arm]["relative_to_native"]))
    with deployment(arm):
        core.shared.dispatch(job)


def score(arm,shard):
    with deployment(arm):
        core.shared.score(arm,shard)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="mode",required=True)
    p = commands.add_parser("dispatch"); p.add_argument("arm",choices=screen.METHODS); p.add_argument("job"); p.add_argument("audit")
    p = commands.add_parser("score"); p.add_argument("arm",choices=screen.METHODS); p.add_argument("shard",type=int)
    a = cli.parse_args()
    if a.mode=="dispatch":
        dispatch(a.arm,a.job,a.audit)
    else:
        score(a.arm,a.shard)
