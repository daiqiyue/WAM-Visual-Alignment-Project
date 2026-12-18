"""Small CPU regression checks for patch indexing and supervision semantics."""
import json
import torch
import numpy as np
from .losses import current_views, relations, cross_view, view_correspondences
from .temporal import dtw
from .common import BASE, write


def main():
    torch.set_num_threads(2)
    torch.manual_seed(1)
    raw = torch.arange(784).reshape(1, 784, 1)
    separated = current_views(raw)
    assert separated[0, 0, 0] == 0 and separated[0, 1, 0] == 14
    assert separated[0, 0, 14] == 28 and separated[0, 1, 14] == 42
    assert int(separated.max()) == 391
    teacher = torch.randn(1, 784, 16)
    memory = teacher.clone().requires_grad_()
    loss, _ = relations([memory], teacher)
    assert float(loss) == 0
    shuffled = teacher.clone()
    shuffled[:, :392] = shuffled[:, :392].flip(1)
    assert float(relations([shuffled], teacher)[0]) > 0
    changed_future = teacher.clone()
    changed_future[:, 392:] += 50
    assert float(relations([changed_future], teacher)[0]) == 0
    grid = torch.randn(1, 2, 14, 2, 14, 32)
    grid[:, 0, :, 1] = grid[:, 0, :, 0]
    paired = grid.reshape(1, 784, 32)
    first, second = view_correspondences(paired)
    assert len(first) == 196 and torch.equal(first, second)
    student = paired.clone().requires_grad_()
    value, details = cross_view([student], paired)
    value.backward()
    assert student.grad[:, :392].abs().sum() > 0
    assert student.grad[:, 392:].abs().sum() == 0
    assert details['matched_patch_retrieval_accuracy'] == 1
    cost = np.abs(np.arange(8)[:, None] - np.arange(8)[None]).astype(float)
    assert np.array_equal(dtw(cost), np.arange(8))
    warped = dtw(np.abs(np.linspace(0, 1, 8)[:, None] - np.linspace(0, 1, 12)[None]))
    assert np.all(np.diff(warped) >= 0)
    write(BASE / 'cpu_checks.json', dict(status='completed',
        camera_row_layout=True, current_future_boundary=True,
        relation_identity_and_shuffle=True, correspondence_known_mapping=True,
        gradient_current_only=True, dtw_identity_and_monotonicity=True,
        CUDA_initialized=torch.cuda.is_initialized()))
    assert not torch.cuda.is_initialized()
    print('CPU alignment-index, target and gradient checks passed')


if __name__ == '__main__':
    main()
