"""Share action noise by physical time on the four-step feedback controller."""

from argparse import ArgumentParser
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

from v33.common import ROOT, digest, now, sha, write
from v420_four_step_feedback import audit_sources, evaluate as base


BASE = Path(__file__).resolve().parent
PLAN = BASE / 'plan.json'
PARENT = base.PLAN
ARM = 'v184_four_steps_time_aligned_action_noise'
READ_ONLY_SAMPLER = ROOT / 'phase1/vendor/DiT4DiT/DiT4DiT/model/modules/action_model/ActionDiT.py'
NATIVE_ROUTER = ROOT / 'alignment/v7/readout.py'
NATIVE_RUNTIME = ROOT / 'alignment/v6/runtime.py'
BASE_CHECKED, BASE_VALIDATE, BASE_TRIAL = base.checked, base.validate, base.run_trial
SPAN = base.SPAN
SHAPE = (1, 8, 8)


def couple(fresh, preceding, index):
    """Keep fresh noise at eight-step boundaries and on four new time slots."""
    assert tuple(fresh.shape) == SHAPE
    if index % 2 == 0:
        return fresh
    assert preceding is not None and tuple(preceding.shape) == SHAPE and preceding.dtype == fresh.dtype
    aligned = fresh.clone()
    aligned[:, :SPAN] = preceding[:, SPAN:]
    return aligned


def fixture():
    import torch

    prior = torch.arange(64).reshape(SHAPE).to(torch.bfloat16)
    fresh = -prior - 1
    actual = couple(fresh, prior, 1)
    assert torch.equal(actual[:, :SPAN], prior[:, SPAN:])
    assert torch.equal(actual[:, SPAN:], fresh[:, SPAN:])
    assert torch.equal(fresh, -prior - 1)
    assert couple(prior, None, 0) is prior and couple(fresh, prior, 2) is fresh


def freeze():
    fixture()
    previous, _ = BASE_CHECKED()
    assert previous['execute_commands'] == SPAN and previous['predict_commands'] == 8
    paths = (Path(__file__), PARENT, Path(base.__file__), Path(audit_sources.__file__), READ_ONLY_SAMPLER,
             NATIVE_ROUTER, NATIVE_RUNTIME, *BASE.glob('*.sbatch'))
    plan = {k: v for k, v in previous.items() if k not in ('utc', 'identity_sha256', 'sources')}
    plan.update(utc=now(), comparison=previous['identity_sha256'], video_noise='same as v420 at every replan',
                action_noise='shift previous action noise four slots at each intermediate replan',
                action_shape=SHAPE, sources={str(p): sha(p) for p in paths})
    plan['identity_sha256'] = digest(plan)
    assert not PLAN.exists()
    write(PLAN, plan)
    print('TIME_ALIGNED_NOISE_LOCKED', plan['identity_sha256'], flush=True)


@contextmanager
def sampled_noise(native, previous, index, witness):
    """Intercept only the single normal draw inside the released action sampler."""
    import torch

    predict = native.predict_action
    randn = torch.randn

    def intercept(*args, **kwargs):
        fresh = randn(*args, **kwargs)
        assert tuple(fresh.shape) == SHAPE and fresh.dtype == torch.bfloat16 and fresh.is_cuda
        assert not witness
        aligned = couple(fresh, previous, index)
        witness.extend((fresh.detach().clone(), aligned.detach().clone()))
        return aligned

    def sample(*args, **kwargs):
        with patch.object(torch, 'randn', intercept):
            return predict(*args, **kwargs)

    with patch.object(native, 'predict_action', sample):
        yield
    assert len(witness) == 2


def run_trial(policy, process, pipe, spec, dest):
    import torch

    native = policy.runtime.model.action_model.native
    assert native.config.action_horizon == 8 and native.config.action_dim == 8
    proposals, choices = [], []
    action = policy.action

    def capture(observation, seed):
        index = policy.calls
        assert index == len(proposals) == len(choices)
        captured = []
        with sampled_noise(native, choices[-1] if choices else None, index, captured):
            value = action(observation, seed)
        fresh, aligned = captured
        proposals.append(fresh)
        choices.append(aligned)
        return value

    with patch.object(policy, 'action', capture):
        receipt = BASE_TRIAL(policy, process, pipe, spec, dest)
    assert len(choices) == (receipt['steps'] + SPAN - 1) // SPAN
    path = dest / 'action_noise.npz'
    np.savez_compressed(path, fresh=torch.stack(proposals).float().cpu().numpy(), used=torch.stack(choices).float().cpu().numpy())
    receipt.update(time_aligned_noise=True, action_noise_sha256=sha(path), carried_replans=len(choices) // 2)
    return receipt


def validate(dest, result, case, model, protocol):
    total = BASE_VALIDATE(dest, result, case, model, protocol)
    path = dest / 'action_noise.npz'
    assert result['time_aligned_noise'] and result['action_noise_sha256'] == sha(path)
    with np.load(path, allow_pickle=False) as values:
        new, used = values['fresh'], values['used']
    assert new.shape == used.shape == (total, *SHAPE)
    assert np.isfinite(new).all() and np.isfinite(used).all()
    np.testing.assert_array_equal(used[::2], new[::2])
    np.testing.assert_array_equal(used[1::2, :, :SPAN], used[0:total - 1:2, :, SPAN:])
    np.testing.assert_array_equal(used[1::2, :, SPAN:], new[1::2, :, SPAN:])
    assert np.all(np.any(used[1::2, :, :SPAN] != new[1::2, :, :SPAN], axis=(1, 2, 3)))
    assert result['carried_replans'] == total // 2
    return total


@contextmanager
def configured():
    with patch.multiple(base, BASE=BASE, PLAN=PLAN, ARM=ARM, run_trial=run_trial, validate=validate):
        yield


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest='stage', required=True)
    stages.add_parser('fixture')
    stages.add_parser('freeze')
    stages.add_parser('score').add_argument('shard', type=int, choices=range(7))
    stages.add_parser('audit').add_argument('jobs', nargs='+')
    args = vars(parser.parse_args())
    stage = args.pop('stage')
    if stage in ('fixture', 'freeze'):
        {'fixture': fixture, 'freeze': freeze}[stage]()
    else:
        with configured():
            {'score': base.score, 'audit': audit_sources.main}[stage](**args)
