"""Exercise jointly active per-view readers and test their shifted controls."""

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from v33.common import sha, write
from v462_gripper_only_retrieval import evaluate as reference

from . import probe as p


def run():
    plan = p.checked()
    field = p.TwoViewCue()
    old = next(iter(reference.anchor().values()))
    source = Path(old['metadata']).with_name('first_current_before_guard.npz')
    with np.load(source, allow_pickle=False) as observed:
        obs = SimpleNamespace(proprio=observed['proprio'], instruction=str(observed['instruction'].item()))
    calls, masks, active = [], [[], []], set()
    video = (torch.zeros(1),)
    token = object()

    @contextmanager
    def hook(view, runtime, offsets):
        assert runtime is token and view not in active
        active.add(view)
        masks[view].append(offsets.numpy().reshape(14, 14).copy())
        assert offsets.count_nonzero() > 0
        yield list(range(32))
        active.remove(view)

    def memory(runtime, current, seed):
        assert runtime is token and current is obs and seed == 472
        return video

    def action(runtime, current, seed, context):
        assert runtime is token and current is obs and seed == 472 and context is video
        calls.append(sorted(active))
        return torch.zeros((8,7))

    # Runner construction must create both providers without using a patched constructor recursively.
    def runner(part):
        assert part == '0' and p.EXT.ROOT == p.ROOT and p.EXT.actions is p.actions
        assert p.EXT.__spec__.name == 'v472_joint_geometric_readout.probe'
        assert isinstance(p.EXT.cue.CleanExternalCue().exterior, p.EXTERIOR_CUE)

    with patch.object(p.EXT, 'run', runner):
        p.run('0')
    regional = p.EXT.replay.slots.regional
    with (patch.object(p.EXT.reader, 'applied', lambda model, x:hook(0, model, x)),
          patch.object(p.wrist.attention, 'wrist_attention', lambda model, x:hook(1, model, x)),
          patch.multiple(regional, memory=memory, action=action)):
        outputs, geometry = p.actions(token, obs, 472, field)
    assert calls == [[], [0,1], [0,1]] and not active and set(outputs) == set(p.ARMS)
    assert all(np.array_equal(second, np.roll(first, (7,7), axis=(0,1))) for first, second in masks)
    p.check_geometry(geometry, field, obs.instruction)
    dest = p.ROOT / 'fixture.json'
    assert not dest.exists()
    write(dest, dict(plan=plan['identity_sha256'], sources={str(source):sha(source), str(Path(__file__)):sha(__file__)},
                     same_video_and_seed=True, both_hooks_active=True, same_shifted_areas=True,
                     model_forward=False, gpu_used=False, areas=geometry['view_areas']))
    print('JOINT_GEOMETRIC_READOUT_CPU_VERIFIED', geometry['view_areas'], flush=True)


if __name__ == '__main__':
    run()
