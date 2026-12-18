"""Direct fixed development evaluation after clean and matched-stage qualification."""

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
from v378_state_conditioned_memory import condition
from v380_multiband_state_memory import development as matching, operators as bands

from . import operators, screen, stage


BASE = screen.BASE
OUT = BASE / "development"
ARM = "pose_and_patch_detail"
REGISTRY = OUT / "registry.json"
FREEZE = core.freeze
BasePolicy = core.shared.prior.locked.Policy


def artifact():
    fit = read(BASE / "verified.json")
    assert fit["plan"] == screen.checked()["identity_sha256"] and fit["qualified"]
    assert fit["plus_inputs"] == fit["optimizer_updates"] == 0
    path = Path(fit["fit"])
    assert sha(path) == fit["fit_sha256"]
    return path


class Policy(BasePolicy):
    def __init__(self, runtime, arm):
        super().__init__(runtime, arm)
        assert arm == ARM and runtime.teacher is None
        plan = read(OUT/ARM/"plan.json")
        path = artifact()
        self.fit_hash = sha(path)
        assert self.fit_hash == plan["atlas_sha256"] and sha(plan["pose_bank"]) == plan["pose_sha256"]
        self.detail, self.axes = screen.asset(path, "cuda")
        self.pose = condition.load(plan["pose_bank"], "cuda")
        self.modes = bands.basis("cuda")
        self.indices = spatial.POSITIONS.cuda().reshape(-1)

    @torch.no_grad()
    def action(self, current, seed):
        original = self.runtime.predict_action

        def corrected(obs, key):
            text = obs.instruction
            counts, tiles, edits, supported = [0,0,0], 0, 0, False
            if text not in self.pose:
                value = original(obs, key)
            else:
                raw = native.memory(self.runtime, obs, key)
                anchor, counts, supported = bands.transform(raw, self.modes, spatial.project(raw, self.modes),
                                                            self.pose[text], obs.proprio)
                coeff = operators.coefficients(raw, self.modes, self.indices, self.axes)
                state = torch.as_tensor(obs.proprio, device=self.modes.device)
                delta, tiles, supported_detail = operators.correction(coeff, self.detail[text], state, self.modes)
                assert supported == supported_detail
                actual = operators.apply(anchor, delta, self.indices, self.axes)
                edits = matching.changed_views(raw, actual, self.indices)
                with patch.object(self.runtime,"predict_action",original):
                    value = native.action(self.runtime, obs, key, actual)
            if self.dest is not None and not getattr(self,"ipc_preflight_active",False):
                assert (self.dest/"canonical_start_guard.json").exists()
                trace = dict(chunk=self.calls, policy_seed=key, edited_layer_views=edits, edited_band_layer_views=counts,
                             active_detail_tiles=tiles, state_supported=supported, fit_sha256=self.fit_hash)
                with (self.dest/"spatial_envelope_trace.jsonl").open("a") as handle:
                    handle.write(json.dumps(trace)+"\n")
            return value

        with patch.object(self.runtime,"predict_action",corrected):
            return super().action(current, seed)


def freeze(job):
    FREEZE(job)
    registry = read(REGISTRY)
    entry = registry["arms"][ARM]
    path = Path(entry["path"])
    plan, fit = read(path), screen.checked()
    plan.update(pose_bank=fit["pose_bank"], pose_sha256=fit["pose_sha256"])
    scope = (BASE / "stage_verified.json", stage.PLAN, Path(__file__), Path(operators.__file__))
    plan["sources"].update({str(f):sha(f) for f in scope})
    plan["identity_sha256"] = digest({k:v for k,v in plan.items() if k!="identity_sha256"})
    write(path,plan)
    entry["identity_sha256"] = plan["identity_sha256"]
    registry["candidate_clean_minimum"] = 19
    registry["identity_sha256"] = digest({k:v for k,v in registry.items() if k!="identity_sha256"})
    write(REGISTRY,registry)


@contextmanager
def branch():
    with patch.multiple(core, BASE=BASE, OUT=OUT, ARM=ARM, REGISTRY=REGISTRY,
                        artifact=artifact, Policy=Policy, freeze=freeze):
        with core.branch(), patch.multiple(core.shared.screen, PLAN=screen.PLAN, checked=screen.checked):
            yield


def dispatch(fit_job, review):
    slurm_done(review)
    if (BASE/"stage_not_run.json").is_file():
        write(OUT/"not_run.json",dict(utc=now(),reason="fixed clean action screen failed"))
        return
    diagnosis = read(BASE/"stage_verified.json")
    assert diagnosis["plan"] == stage.checked()["identity_sha256"]
    if not diagnosis["qualified_for_direct_dev"]:
        write(OUT/"not_run.json",dict(utc=now(),reason="fixed matched-stage action screen failed",
                                      stage_identity=diagnosis["plan"]))
        return
    fit = read(BASE/"verified.json")
    source = BASE/f"GPU_{fit_job}/completed.json"
    assert fit["qualified"] and fit["job"] == fit_job and fit["source_sha256"] == sha(source)
    record = BASE/"verified_action_screen.json"
    assert not record.exists()
    write(record,dict(job=fit_job, source=str(source), source_sha256=fit["source_sha256"], eligible_for_development=True))
    with branch():
        core.shared.dispatch(fit_job)


def score(arm, shard):
    with branch():
        core.shared.score(arm, shard)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("dispatch", "score"))
    cli.add_argument("arg1")
    cli.add_argument("arg2")
    args = cli.parse_args()
    if args.mode == "dispatch":
        dispatch(args.arg1, args.arg2)
    else:
        score(args.arg1, int(args.arg2))
