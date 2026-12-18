"""Prove that grouped teacher alignment reaches full-C0 sampled actions."""
import copy
import io
import json
import os
from pathlib import Path

import numpy as np
import torch

from v6.checkpoint import rng, restore_rng
from v6.data import Windows
from v33.common import allocation, now, sha, write
from v34.verify_training import same_values
from v111_scratch_multilayer_head.common import plan
from v111_scratch_multilayer_head.runtime import Runtime

from .matched_update import adapter_gradient_calibration, apply_update
from .model import GroupedPatchActionHead
from .teacher import FrozenPatchTeacher

BASE = Path(__file__).resolve().parent


def main():
    allocation()
    assert torch.cuda.is_available()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    cpu_head = json.loads((BASE / 'CPU_completed.json').read_text())
    cpu_teacher = json.loads((BASE / 'teacher_CPU_completed.json').read_text())
    cpu_update = json.loads((BASE / 'matched_CPU_7185084.json').read_text())
    assert cpu_head['status'] == 'passed_grouped_patch_action_head_CPU_contract'
    assert cpu_teacher['status'] == 'passed_actual_clean_frame_grouped_patch_targets_CPU'
    assert all(sha(BASE / filename) == value for filename, value in cpu_head['sources'].items())
    assert sha(BASE / 'teacher.py') == cpu_teacher['teacher_source_sha256']
    assert cpu_update['status'] == 'passed_matched_grouped_patch_update_CPU'
    assert all(sha(BASE / filename) == value for filename, value in cpu_update['sources'].items())
    config = plan()
    out = BASE / ('GPU_' + os.environ['SLURM_JOB_ID'])
    out.mkdir()
    runtime = Runtime(out, config)
    dataset = Windows('train')
    sample = dataset.get(0)
    assert bool(sample['future_valid'].all())
    feature_seed = 100000
    action_seed = 7
    features = runtime.features(sample['current'], feature_seed)
    plain = runtime.predict_action(sample['current'], action_seed)
    aligned = GroupedPatchActionHead(config['width'], seed=config['head_seed']).cuda().eval()
    assert same_values(runtime.model.state_dict(), aligned.action_head.state_dict())
    runtime.model = aligned
    start = runtime.predict_action(sample['current'], action_seed)
    assert all(np.array_equal(a, b) for a, b in zip(plain, start))
    assert all(not value.requires_grad for value in features.values())

    teacher = FrozenPatchTeacher('cuda')
    targets, token_mask = teacher.targets(sample, dataset)
    assert targets.shape == (1, 784, 768) and token_mask.all()
    assert torch.isfinite(targets).all() and not targets.requires_grad
    assert all(not p.requires_grad for p in teacher.model.parameters())
    del teacher
    actions = torch.from_numpy(sample['actions']).cuda()[None]
    mask = torch.from_numpy(sample['action_mask']).cuda()[None]
    state = torch.from_numpy(sample['state']).cuda()[None]
    opt = torch.optim.AdamW(aligned.parameters(), lr=1e-4, betas=(.9, .95), weight_decay=1e-8)
    calibration = adapter_gradient_calibration(aligned, features, actions, mask, state,
                                               targets, token_mask, seed=429)

    opt.zero_grad(set_to_none=True)
    with torch.autocast('cuda', torch.bfloat16):
        patch_loss = aligned.patch_loss(aligned.action_features(features), targets, token_mask)
    assert torch.isfinite(patch_loss)
    patch_loss.backward()
    adapter_grad = float(aligned.video_adapter_up.weight.grad.norm())
    assert adapter_grad > 0 and aligned.action_head.projection.weight.grad is None
    opt.step()
    after = runtime.predict_action(sample['current'], action_seed)
    assert not np.array_equal(start[0], after[0])
    assert all(p.grad is None for p in runtime.encoder.model.parameters())

    aligned.train()
    buffer = io.BytesIO()
    torch.save(dict(model=aligned.state_dict(), optimizer=opt.state_dict(), rng=rng()), buffer)
    buffer.seek(0)
    saved = torch.load(buffer, map_location='cpu', weights_only=False)

    def step():
        measured = apply_update(aligned, opt, features, actions, mask, state, seed=429,
                                teacher_targets=targets, teacher_mask=token_mask,
                                alignment_weight=.01)
        assert float(aligned.action_head.projection.weight.grad.norm()) > 0
        assert float(aligned.video_adapter_down.weight.grad.norm()) > 0
        return copy.deepcopy(aligned.state_dict()), copy.deepcopy(opt.state_dict()), rng(), measured

    expected = step()
    aligned.load_state_dict(saved['model'], strict=True)
    opt.load_state_dict(saved['optimizer'])
    restore_rng(saved['rng'])
    actual = step()
    assert same_values(expected, actual)
    with_projector = runtime.predict_action(sample['current'], action_seed)
    del aligned.patch_projector
    without_projector = runtime.predict_action(sample['current'], action_seed)
    assert all(np.array_equal(a, b) for a, b in zip(with_projector, without_projector))
    record = dict(utc=now(), status='passed_full_C0_grouped_patch_alignment_GPU_smoke',
                  GPU_job=os.environ['SLURM_JOB_ID'], clean_sample=sample['key'],
                  incoming_C0_features_have_future_noise_only=True, initial_physical_actions_exact=True,
                  patch_only_adapter_gradient=adapter_grad, patch_only_update_changes_physical_actions=True,
                  backbone_frozen_gradient_absent=True, checkpoint_next_update_exact=True,
                  physical_actions_without_projector_exact=True, checkpoint_storage_bytes=0,
                  transient_optimizer_updates=3, retained_optimizer_updates=0, new_rollouts=0,
                  one_window_gradient_calibration=calibration,
                  teacher_target_shape=list(targets.shape),
                  sources={name: sha(BASE / name) for name in
                           ('model.py', 'teacher.py', 'matched_update.py', 'qualify_gpu.py', 'GPU.sbatch')})
    write(out / 'completed.json', record)
    print(record, flush=True)


if __name__ == '__main__':
    main()
