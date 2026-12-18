"""Verify grouped targets from actual clean LIBERO frames and pinned DINOv2."""
import os
from pathlib import Path

import torch

from v6.data import Windows
from v33.common import now, sha, write

from .teacher import ASSET, OFFSETS, FrozenPatchTeacher

BASE = Path(__file__).resolve().parent


def main():
    assert not torch.cuda.is_available()
    torch.set_num_threads(4)
    train = Windows('train')
    val = Windows('validation')
    assert not {ep['episode_index'] for ep in train.episodes} & {ep['episode_index'] for ep in val.episodes}
    teacher = FrozenPatchTeacher('cpu')
    rows = []
    for data in (train, val):
        window = data.get(0)
        grouped, mask = teacher.targets(window, data)
        assert grouped.shape == (1, 784, 768) and mask.shape == (1, 784)
        assert torch.isfinite(grouped).all() and not grouped.requires_grad
        valid_future = bool(window['future_valid'].all())
        assert int(mask.sum()) == 392 * (1 + valid_future)
        current_norms = grouped[:, :392].norm(dim=-1)
        assert torch.allclose(current_norms, torch.ones_like(current_norms), atol=1e-5, rtol=0)
        assert not torch.equal(grouped[:, :392], grouped[:, 392:])
        row = dict(split=data.split, window=window['key'], episode=window['episode_index'],
                   offsets=OFFSETS, target_shape=list(grouped.shape), valid_token_count=int(mask.sum()))
        rows.append(row)
        print(row, flush=True)
    assert not any(p.requires_grad or p.grad is not None for p in teacher.model.parameters())
    write(BASE / 'teacher_CPU_completed.json', dict(
        utc=now(), CPU_job=os.environ['SLURM_JOB_ID'], status='passed_actual_clean_frame_grouped_patch_targets_CPU',
        windows=rows, frozen_weights=True, persistent_feature_cache=False,
        teacher_weights_sha256=sha(ASSET / 'model.safetensors'), teacher_source_sha256=sha(BASE / 'teacher.py'),
        CPU_FP32_extraction=True, GPU_extraction_not_qualified=True, training_updates=0, rollouts=0))


if __name__ == '__main__':
    main()
