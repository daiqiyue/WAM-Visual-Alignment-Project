"""Verify dispatch isolation and same-memory/same-seed wrist arm calls."""

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from v33.common import sha, write

from . import probe as p


def run():
    plan = p.checked()
    original_root, original_actions = p.base.ROOT, p.base.actions

    def runner(part):
        assert part == '0' and p.base.ROOT == p.ROOT and p.base.actions is p.actions
        assert p.base.cue.CleanExternalCue is p.cue.CleanWristCue
        assert p.base.__spec__.name == 'v469_dynamic_wrist_readout.probe'

    with patch.object(p.base, 'run', runner):
        p.run('0')
    assert p.base.ROOT == original_root and p.base.actions is original_actions
    field = p.cue.CleanWristCue()
    validation = p.read(p.cue.probe.PLAN)
    item = validation['held'][0]
    src = Path(item['parquet'])
    assert sha(src) == item['sha256']
    states, moves = p.cue.probe.geometry.read_episode(SimpleNamespace(root=src.parents[2]),
                                                       dict(episode_index=item['episode'], length=item['length']))
    where = p.cue.probe.projection.probe.first_approach(moves) - 16
    instruction = next(k for k, v in field.by_instruction.items() if v[0] == item['task'])
    obs = SimpleNamespace(instruction=instruction, proprio=states[where])
    fixture_model = object()
    same_memory = (torch.zeros(1),)
    mask, seen = [], []

    def memory(runtime, current, seed):
        assert runtime is fixture_model and current is obs and seed == 469
        return same_memory

    def action(runtime, current, seed, tokens):
        assert runtime is fixture_model and current is obs and tokens is same_memory
        seen.append(seed)
        return torch.zeros((8, 7))

    @contextmanager
    def apply(runtime, offsets):
        assert runtime is fixture_model
        mask.append(offsets.numpy().reshape(14, 14).copy())
        assert offsets.count_nonzero() > 0
        yield list(range(32))

    regional = p.base.replay.slots.regional
    before = torch.random.get_rng_state()
    with (patch.multiple(regional, memory=memory, action=action),
          patch.object(p.attention, 'wrist_attention', apply)):
        plans, metadata = p.actions(fixture_model, obs, 469, field)
    assert set(plans) == set(p.ARMS) and seen == [469, 469, 469]
    assert np.array_equal(mask[1], np.roll(mask[0], (7, 7), axis=(0, 1)))
    assert torch.equal(before, torch.random.get_rng_state())
    p.check_geometry(metadata, field, obs.instruction)
    out = p.ROOT / 'fixture.json'
    assert not out.exists()
    write(out, dict(plan=plan['identity_sha256'], code_sha256=sha(__file__), routing_scoped=True,
                    uses_one_memory_same_seed=True, runtime_pose_shape=8, gpu_used=False, model_forward=False))
    print('DYNAMIC_WRIST_ACTION_CPU_FIXTURE_OK', metadata['area'], flush=True)


if __name__ == '__main__':
    run()
