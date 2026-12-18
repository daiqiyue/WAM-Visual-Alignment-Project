"""Loss/map regression and actual core-path tests, no model/GPU execution."""
from argparse import Namespace
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
import torch
from v6 import train as core
from v6.teachers import arrange_patches
from v6.data import Windows
from .common import BASE, ROOT, MODE, now, plan, location, sha, write
from .losses import temporal_delta, time_view


class CapturedConstructor(Exception): pass


def main():
    identity = plan(); torch.set_num_threads(1)
    target = torch.arange(2*2*14*14*3, dtype=torch.float64).reshape(2, 2, 14, 14, 3)
    packed = arrange_patches(target)
    assert torch.equal(time_view(packed), target.reshape(1, 2, 2, 196, 3))
    torch.manual_seed(44)
    t = torch.randn(1, 784, 5, dtype=torch.float64, requires_grad=True)
    p = torch.randn(1, 784, 5, dtype=torch.float64, requires_grad=True)
    loss, details = temporal_delta(p, t, [True], [.001, .001])
    gp, gt = torch.autograd.grad(loss, [p, t], allow_unused=True)
    assert gt is None and gp is not None and torch.isfinite(gp).all()
    g = time_view(gp); assert torch.allclose(g[:, 0], -g[:, 1])
    same, _ = temporal_delta(t.detach(), t, [True], [.001, .001]); assert same == 0
    shifted, _ = temporal_delta(p + 3., t, [True], [.001, .001])
    assert torch.allclose(loss, shifted, rtol=1e-6, atol=1e-6)
    invalid, _ = temporal_delta(p, t, [False], [.001, .001]); assert invalid == 0
    assert abs(details['zero_change_MSE'] - 1.) < 1e-6
    paths = []
    for arm, stage in [('zero', 'smoke16'), ('delta', 'smoke16'), ('delta', 'smallfit512'),
                       ('delta', 'full5000'), ('delta', 'full10000'), ('delta', 'full15000'), ('delta', 'full20000')]:
        expected = location(arm, stage); captured = []
        def capture(destination, mode, seed):
            assert mode == MODE and seed == 0; captured.append(Path(destination)); raise CapturedConstructor()
        with tempfile.TemporaryDirectory(prefix='researcher_v44_paths_') as directory:
            temporary = Path(directory)
            with patch.object(core, 'BASE', temporary), patch.object(core, 'Runtime', capture), \
                 patch.object(core.torch.cuda, 'empty_cache', lambda: None), \
                 patch.object(core.torch.cuda, 'manual_seed_all', lambda *_: None):
                try: core.run(Namespace(label=expected.parents[1].name, seed=0, updates=16,
                    small_fit=False, resume=None, weight=.1), MODE)
                except CapturedConstructor: pass
            assert len(captured) == 1 and captured[0].relative_to(temporary) == expected.relative_to(BASE)
            paths.append(str(expected.relative_to(BASE)))
    reference = Path(identity['reference_models']['patch']['checkpoint'])
    assert sha(reference) == identity['reference_models']['patch']['sha256']
    training, validation = Windows('train'), Windows('validation')
    train_ids = {e['episode_index'] for e in training.episodes}
    val_ids = {e['episode_index'] for e in validation.episodes}
    assert len(train_ids) == 308 and len(val_ids) == 71 and not train_ids & val_ids
    write(BASE / 'preflight.json', dict(status='completed', utc=now(), plan_sha256=identity['identity_sha256'],
        teacher_time_view_grid_correct=True, teacher_loss_only_stop_gradient=True,
        current_future_gradients_opposite=True, zero_change_reference_exact=True,
        invalid_future_mask_correct=True, common_time_offset_invariance=True,
        actual_core_output_paths=paths, GPU_computation=False, reference_checkpoint_read_only_hash_verified=True))


if __name__ == '__main__': main()
