"""Evaluate the approved frozen policies with the native progressive seed."""

from argparse import ArgumentParser
import json
from pathlib import Path
from unittest.mock import patch

from v33.common import digest, sha, write
from v365_camera_isolation import development as evaluator
from v393_camera_seed_contract.policy import TIMED_POLICY

from . import screen, symmetry


BASE = screen.BASE
OUT = BASE / 'development'
REGISTRY = OUT / 'registry.json'
ORIGINAL_FREEZE = evaluator.freeze


class Policy(evaluator.Policy):
    def action(self, current, seed):
        record = self.dest is not None and not getattr(self, 'ipc_preflight_active', False)
        chunk = self.calls
        arm = self.recipe['arm']
        if chunk == 0 and record:
            target = self.dest / 'camera_recipe.json'
            assert not target.exists()
            write(target, self.recipe)
        received = []

        def predict(observation, chunk_seed):
            assert chunk_seed == seed + chunk
            value, video_seed = symmetry.action(self.runtime, observation, chunk_seed, arm)
            assert video_seed == chunk_seed
            received.append(video_seed)
            return value

        with patch.object(self.runtime, 'predict_action', predict):
            value = TIMED_POLICY.action(self, current, seed)
        assert self.calls == chunk + 1 and received == [seed + chunk]
        if record:
            with (self.dest / 'actual_video_noise_seed.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(chunk=chunk, actual_video_seed=received[0])) + '\n')
        return value


def freeze(job):
    ORIGINAL_FREEZE(job)
    registry, design = screen.read(REGISTRY), screen.checked()
    registry['candidate_clean_minimum'] = design['required_clean_successes']
    qualification = BASE / f'GPU_{job}' / 'runtime_checks.json'
    evidence = screen.read(qualification)
    assert evidence['native_exact']
    for arm, entry in registry['arms'].items():
        assert evidence['ipc'][arm]['bitwise_equal_physical_actions']
        target = Path(entry['path'])
        plan = screen.read(target)
        plan['recipe'].update(
            video_seed_rule='same native base seed plus actual chunk index verified at prepare_current',
            partner_future_noise='negative of native' if arm == symmetry.ARMS[0] else 'independent Gaussian',
            partner_seed_offset=None if arm == symmetry.ARMS[0] else symmetry.PARTNER_OFFSET,
            qualification=sha(qualification),
        )
        files = (Path(__file__), Path(symmetry.__file__), qualification)
        plan['sources'].update({str(path): sha(path) for path in files})
        plan['recipe_sha256'] = digest(plan['recipe'])
        plan['identity_sha256'] = digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
        entry['identity_sha256'] = plan['identity_sha256']
        write(target, plan)
    registry['identity_sha256'] = digest({k: v for k, v in registry.items() if k != 'identity_sha256'})
    write(REGISTRY, registry)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest='stage', required=True)
    modes.add_parser('dispatch').add_argument('job')
    gpu = modes.add_parser('score')
    gpu.add_argument('arm', choices=symmetry.ARMS)
    gpu.add_argument('shard', type=int)
    args = cli.parse_args()
    with patch.multiple(evaluator, BASE=BASE, OUT=OUT, REGISTRY=REGISTRY, screen=screen, Policy=Policy, freeze=freeze):
        if args.stage == 'dispatch':
            evaluator.dispatch(args.job)
        else:
            evaluator.score(args.arm, args.shard)
