"""Run the clean-qualified all-band candidate on the fixed development cases."""

from argparse import ArgumentParser
from contextlib import contextmanager
import json
from pathlib import Path
from unittest.mock import patch

import torch

from v33.common import digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v273_wrist_region_action_causality import diagnose as native
from v375_current_spatial_envelope import development as core, spatial
from v376_spatial_band_causality.probe import packed
from v378_state_conditioned_memory import condition

from . import operators, screen


BASE = screen.BASE
OUT = BASE / "development"
ARM = "multiband_state_memory"
REGISTRY = OUT / "registry.json"
SHARED = core.shared
MIN_CLEAN = 19


def artifact():
    proof = read(BASE / "verified.json")
    assert proof["plan"] == screen.checked()["identity_sha256"]
    assert proof["plus_inputs"] == proof["optimizer_updates"] == 0
    assert proof["results"]["all_bands"]["passes"]
    bank = Path(proof["fit"])
    assert sha(bank) == proof["fit_sha256"]
    return bank


def changed_views(old, new, indices):
    if old is new:
        return 0
    return int((packed(old, indices) != packed(new, indices)).flatten(-2).any(-1).sum())


class Policy(SHARED.prior.locked.Policy):
    def __init__(self, runtime, arm):
        super().__init__(runtime, arm)
        assert arm == ARM and runtime.teacher is None
        path = artifact()
        self.fit_hash = sha(path)
        assert read(OUT / ARM / "plan.json")["atlas_sha256"] == self.fit_hash
        self.bank = condition.load(path, "cuda")
        self.basis = operators.basis("cuda")
        self.indices = spatial.POSITIONS.to("cuda").reshape(-1)

    @torch.no_grad()
    def action(self, current, seed):
        original = self.runtime.predict_action

        def calibrated(obs, key):
            row = self.bank.get(obs.instruction)
            edits, counts, support = 0, [0, 0, 0], False
            if row is None:
                result = original(obs, key)
            else:
                mem = native.memory(self.runtime, obs, key)
                coeff = spatial.project(mem, self.basis)
                updated, counts, support = operators.transform(mem, self.basis, coeff, row, obs.proprio)
                edits = changed_views(mem, updated, self.indices)
                with patch.object(self.runtime, "predict_action", original):
                    result = native.action(self.runtime, obs, key, updated)
            if self.dest is not None and not getattr(self, "ipc_preflight_active", False):
                assert (self.dest / "canonical_start_guard.json").exists()
                trace = dict(chunk=self.calls, policy_seed=key, edited_layer_views=edits,
                             edited_band_layer_views=counts, state_supported=support, fit_sha256=self.fit_hash)
                with (self.dest / "spatial_envelope_trace.jsonl").open("a") as stream:
                    stream.write(json.dumps(trace) + "\n")
            return result

        with patch.object(self.runtime, "predict_action", calibrated):
            return super().action(current, seed)


def freeze(job):
    core.freeze(job)
    registry = read(REGISTRY)
    entry = registry["arms"][ARM]
    path = Path(entry["path"])
    plan = read(path)
    for f in (Path(__file__), Path(operators.__file__), Path(condition.__file__)):
        plan["sources"][str(f)] = sha(f)
    plan["identity_sha256"] = digest({k: v for k, v in plan.items() if k != "identity_sha256"})
    write(path, plan)
    entry["identity_sha256"] = plan["identity_sha256"]
    registry["candidate_clean_minimum"] = MIN_CLEAN
    registry["identity_sha256"] = digest({k: v for k, v in registry.items() if k != "identity_sha256"})
    write(REGISTRY, registry)


@contextmanager
def branch():
    with (patch.multiple(core, BASE=BASE, OUT=OUT, ARM=ARM, REGISTRY=REGISTRY),
          patch.multiple(SHARED, BASE=BASE, OUT=OUT, ARM=ARM, REGISTRY=REGISTRY, Policy=Policy,
                         freeze=freeze, summarize=core.summarize),
          patch.multiple(SHARED.screen, BASE=BASE, PLAN=screen.PLAN, ATLAS=artifact(), checked=screen.checked)):
        yield


def dispatch(job, review):
    slurm_done(review)
    proof = read(BASE / "verified.json")
    assert proof["job"] == job
    completed = BASE / f"GPU_{job}/completed.json"
    assert sha(completed) == proof["source_sha256"]
    record = BASE / "verified_action_screen.json"
    assert not record.exists()
    qualified = proof["results"]["all_bands"]["passes"]
    write(record, dict(job=job, source=str(completed), source_sha256=proof["source_sha256"],
                       eligible_for_development=qualified))
    if qualified:
        with branch():
            SHARED.dispatch(job)
    else:
        write(OUT / "not_run.json", dict(utc=now(), outcome="all-band arm failed original clean action threshold"))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    control = subs.add_parser("dispatch")
    control.add_argument("job")
    control.add_argument("review")
    worker = subs.add_parser("score")
    worker.add_argument("arm")
    worker.add_argument("shard",type=int)
    a = parser.parse_args()
    if a.command == "dispatch":
        dispatch(a.job, a.review)
    else:
        with branch():
            SHARED.score(a.arm, a.shard)
