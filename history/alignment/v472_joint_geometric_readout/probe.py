"""Measure joint two-camera geometric reweighting through the actual action reader."""

from argparse import ArgumentParser
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from v33.common import digest, sha, write
from v469_dynamic_wrist_readout import probe as wrist


ROOT = Path(__file__).resolve().parent
PLAN = ROOT / 'plan.json'
EXT = wrist.base
EXTERIOR_CUE = EXT.cue.CleanExternalCue
ARMS = EXT.ARMS
read = EXT.read


class TwoViewCue(wrist.cue.CleanWristCue):
    def __init__(self):
        super().__init__()
        self.exterior = EXTERIOR_CUE()

    def weights(self, instruction, proprio, shifted=False):
        return self.exterior.weights(instruction, shifted), super().weights(instruction, proprio, shifted)


@contextmanager
def apply(runtime, external, wrist_view):
    with EXT.reader.applied(runtime, external) as first, wrist.attention.wrist_attention(runtime, wrist_view) as second:
        yield first, second


def actions(runtime, obs, seed, field):
    import torch

    regional = EXT.replay.slots.regional
    memory = regional.memory(runtime, obs, seed)
    result = {'native':regional.action(runtime, obs, seed, memory).tolist()}
    areas = []
    for shifted, arm in enumerate(ARMS[1:]):
        maps = field.weights(obs.instruction, obs.proprio, bool(shifted))
        counts = [int(np.count_nonzero(region)) for region in maps]
        areas.append(counts)
        directions = [torch.from_numpy(region.ravel()).to(memory[0].device) for region in maps]
        with apply(runtime, *directions) as calls:
            result[arm] = regional.action(runtime, obs, seed, memory).tolist()
        assert all(len(hooks) == (32 if n else 0) for hooks, n in zip(calls, counts, strict=True))
    assert areas[0] == areas[1]
    return result, dict(task=field.by_instruction[obs.instruction][0], area=sum(areas[0]),
                        view_areas=areas[0], current_proprio=obs.proprio.tolist())


def check_geometry(receipt, field, instruction):
    assert receipt['task'] == field.by_instruction[instruction][0]
    current = np.asarray(receipt['current_proprio'], dtype=np.float32)
    counts = [int(np.count_nonzero(mask)) for mask in field.weights(instruction, current)]
    assert counts == receipt['view_areas'] and sum(counts) == receipt['area']


def freeze():
    assert not PLAN.exists()
    ext, head = EXT.checked(), wrist.checked()
    keys = ('archive', 'checkpoint', 'parts', 'pairs', 'leads', 'held', 'arms')
    assert all(ext[k] == head[k] for k in keys)
    potential = ROOT.parent / 'v470_geometric_action_correction/cross_view_linear_readback.json'
    rec = read(potential)
    assert not rec['model_forward'] and not rec['policy_is_deployable']
    assert all(sha(path) == h for path,h in rec['sources'].items())
    files = (Path(__file__), EXT.PLAN, wrist.PLAN, Path(EXT.__file__), Path(wrist.__file__),
             Path(EXT.reader.__file__), Path(wrist.attention.__file__), potential,
             EXT.ROOT / 'verified.json', wrist.ROOT / 'verified.json', ROOT / 'fixture.py',
             ROOT / 'GPU.sbatch', ROOT / 'CPU.sbatch')
    p = {k:ext[k] for k in keys}
    p.update(sources={str(f):sha(f) for f in files}, plus_fit_inputs=0, optimizer_updates=0, new_rollouts=0,
             intervention='Two disjoint current-camera domains. Each region reweights only within its view.',
             control='Shift both fixed masks seven cells on each axis; keep each camera mass and eight-step sampling fixed.')
    p['identity_sha256'] = digest(p)
    write(PLAN, p)
    print('JOINT_GEOMETRIC_READOUT_LOCKED', p['identity_sha256'], flush=True)


def checked():
    p = read(PLAN)
    assert p['identity_sha256'] == digest({k:v for k,v in p.items() if k != 'identity_sha256'})
    assert all(sha(f) == h for f,h in p['sources'].items())
    return p


def run(part):
    spec = SimpleNamespace(name='v472_joint_geometric_readout.probe')
    with (patch.multiple(EXT, ROOT=ROOT, checked=checked, actions=actions, __spec__=spec),
          patch.object(EXT.cue, 'CleanExternalCue', TwoViewCue)):
        EXT.run(part)


def render(part, suite, path):
    with patch.object(EXT, 'ROOT', ROOT):
        EXT.render(part, suite, path)


def audit(job0, job1):
    with (patch.multiple(wrist, ROOT=ROOT, checked=checked, check_geometry=check_geometry),
          patch.object(wrist.cue, 'CleanWristCue', TwoViewCue)):
        wrist.audit(job0, job1)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='stage', required=True)
    sub.add_parser('freeze')
    sub.add_parser('run').add_argument('part', choices=('0', '1'))
    worker = sub.add_parser('render')
    worker.add_argument('part', choices=('0', '1'))
    worker.add_argument('suite', choices=('clean', 'plus'))
    worker.add_argument('path')
    independent = sub.add_parser('audit')
    independent.add_argument('job0')
    independent.add_argument('job1')
    args = vars(cli.parse_args())
    {'freeze':freeze,'run':run,'render':render,'audit':audit}[args.pop('stage')](**args)
