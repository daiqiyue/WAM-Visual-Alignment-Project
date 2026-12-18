"""Run a paired update from identical head states with controlled action RNG."""
import copy
import os
from pathlib import Path

import torch

from v33.common import now, sha, write
from v34.verify_training import same_values

from .matched_update import adapter_gradient_calibration, apply_update
from .model import GroupedPatchActionHead, group_patch_targets

BASE = Path(__file__).resolve().parent


def main():
    assert not torch.cuda.is_available()
    torch.set_num_threads(2)
    torch.manual_seed(113000)
    control = GroupedPatchActionHead(width=32, video_dim=32, rank=4, teacher_dim=8)
    aligned = copy.deepcopy(control)
    assert same_values(control.state_dict(), aligned.state_dict())
    features = {layer: torch.randn(2, 784, 32).bfloat16() for layer in (8, 17, 27)}
    actions = torch.randn(2, 8, 8)
    action_mask = torch.ones_like(actions)
    proprio = torch.randn(2, 1, 16)
    target, target_mask = group_patch_targets(
        torch.randn(2, 5, 2, 14, 14, 8), torch.tensor([[True]*4, [True, True, True, False]]))
    assert target_mask.sum(dim=1).tolist() == [784, 392]
    rng = torch.random.get_rng_state()
    calibration = adapter_gradient_calibration(aligned, features, actions, action_mask, proprio,
                                               target, target_mask, seed=429)
    assert same_values(control.state_dict(), aligned.state_dict())
    assert all(param.grad is None for param in aligned.parameters())
    assert torch.equal(rng, torch.random.get_rng_state())

    control_opt = torch.optim.AdamW(control.parameters(), lr=1e-4, betas=(.9, .95), weight_decay=1e-8)
    aligned_opt = torch.optim.AdamW(aligned.parameters(), lr=1e-4, betas=(.9, .95), weight_decay=1e-8)
    control_metrics = apply_update(control, control_opt, features, actions, action_mask, proprio, seed=429)
    aligned_metrics = apply_update(aligned, aligned_opt, features, actions, action_mask, proprio, seed=429,
                                   teacher_targets=target, teacher_mask=target_mask, alignment_weight=.01)
    assert control_metrics['action_FM'] == aligned_metrics['action_FM']
    assert control_metrics['patch_loss'] is None and aligned_metrics['patch_loss'] > 0
    assert all(param.grad is None for param in control.patch_projector.parameters())
    assert not torch.equal(control.video_adapter_up.weight, aligned.video_adapter_up.weight)
    assert torch.equal(rng, torch.random.get_rng_state())
    print(dict(calibration=calibration, control=control_metrics, aligned=aligned_metrics), flush=True)
    write(BASE / ('matched_CPU_' + os.environ['SLURM_JOB_ID'] + '.json'), dict(
        utc=now(), status='passed_matched_grouped_patch_update_CPU', CPU_job=os.environ['SLURM_JOB_ID'],
        initial_heads_exact=True, identical_action_FM_under_matched_rng=True,
        same_inputs_and_masks=True, control_projector_no_gradient=True,
        aligned_adapter_differs_after_update=True, caller_rng_preserved=True,
        calibration_no_parameter_update=True, synthetic_gradient_calibration=calibration,
        measured_control=control_metrics, measured_alignment=aligned_metrics,
        training_updates=0, new_rollouts=0, synthetic_CPU_updates=2,
        sources={name: sha(BASE / name) for name in
                 ('model.py', 'matched_update.py', 'qualify_matched_cpu.py', 'window_coverage.json')}))


if __name__ == '__main__':
    main()
