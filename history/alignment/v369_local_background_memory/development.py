"""Run the predeclared local reader policy in the fixed development simulator."""

from argparse import ArgumentParser
from contextlib import contextmanager
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from v33.common import digest, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v367_clean_static_background import development as shared

from . import probe


BASE = probe.BASE
OUT = BASE / 'development'
ARM = 'local_background_memory'
FIXED_FREEZE = shared.freeze


class Policy(shared.prior.locked.Policy):
    def __init__(self, runtime, arm):
        super().__init__(runtime, arm)
        assert arm == ARM and runtime.teacher is None
        self.atlas_sha = sha(probe.robust.ATLAS)
        assert probe.read(OUT / ARM / 'plan.json')['atlas_sha256'] == self.atlas_sha
        _, self.bank = probe.fit_bank()

    def action(self, current, seed):
        original = self.runtime.predict_action

        def local(obs, key):
            updated, alpha = probe.correction(obs, self.bank)
            count = int(np.count_nonzero((updated.image != obs.image).any(axis=2)))
            if self.dest is not None and not getattr(self, 'ipc_preflight_active', False):
                assert (self.dest / 'canonical_start_guard.json').exists()
                trace = dict(chunk=self.calls, policy_seed=key, changed_external_pixels=count,
                             local_grid_cells=int((alpha > 0).sum()), atlas_sha256=self.atlas_sha)
                with (self.dest / 'external_correction_trace.jsonl').open('a') as log:
                    log.write(json.dumps(trace) + '\n')
            if not alpha.any():
                return original(obs, key)
            a, b = (probe.native.memory(self.runtime, x, key) for x in (obs, updated))
            with patch.object(self.runtime, 'predict_action', original):
                return probe.native.action(self.runtime, obs, key, probe.blend(a, b, alpha))

        with patch.object(self.runtime, 'predict_action', local):
            return super().action(current, seed)


def freeze(job):
    with patch.object(shared.screen, 'checked', probe.checked):
        FIXED_FREEZE(job)
    registry_path = OUT / 'registry.json'
    registry = probe.read(registry_path)
    entry = registry['arms'][ARM]
    path = Path(entry['path'])
    plan = probe.read(path)
    plan['sources'][str(Path(__file__))] = sha(Path(__file__))
    plan['identity_sha256'] = digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    write(path, plan)
    entry['identity_sha256'] = plan['identity_sha256']
    registry['identity_sha256'] = digest({k: v for k, v in registry.items() if k != 'identity_sha256'})
    write(registry_path, registry)


@contextmanager
def execution_common():
    with (patch.multiple(shared, BASE=BASE, OUT=OUT, ARM=ARM, REGISTRY=OUT / 'registry.json',
                         freeze=freeze, Policy=Policy),
          patch.multiple(shared.screen, BASE=BASE, PLAN=probe.PLAN, ATLAS=probe.robust.ATLAS)):
        yield


def dispatch(job):
    slurm_done(job)
    if not (BASE / 'verified.json').exists():
        probe.audit(job)
    proof = probe.read(BASE / 'verified.json')
    assert proof['job'] == job
    clean = BASE / f'GPU_{job}/clean.json'
    assert sha(clean) == proof['clean_sha256']
    gate = BASE / 'verified_action_screen.json'
    if not gate.exists():
        write(gate, dict(job=job, source=str(clean), source_sha256=proof['clean_sha256'],
                         eligible_for_development=proof['clean_eligible'], clean_ratios=proof['clean_ratios'],
                         background_diagnostics_not_used_for_admission=True))
    with execution_common():
        shared.dispatch(job)


def score(arm, shard):
    assert arm == ARM
    with execution_common():
        shared.score(arm, shard)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='stage', required=True)
    sub.add_parser('dispatch').add_argument('job')
    a = sub.add_parser('score')
    a.add_argument('arm')
    a.add_argument('shard', type=int)
    args = parser.parse_args()
    if args.stage == 'dispatch':
        dispatch(args.job)
    else:
        score(args.arm, args.shard)
