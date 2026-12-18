"""Padding, temporal validity and teacher-gradient tests; no policy models."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

import torch
from objective import masked_reference_loss

HERE = Path(__file__).resolve().parent


def main():
    assert os.environ.get('SLURM_JOB_PARTITION') == 'ice-cpu'
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    torch.set_num_threads(1)
    mask = torch.zeros(8, 8); mask[:6, :7] = 1
    raw = torch.full((4, 8, 8), 2.)
    raw[:, :, 7] = float('nan'); raw[:, 6:, :] = float('nan')
    prediction = raw.requires_grad_()
    target = torch.zeros_like(prediction, requires_grad=True)
    loss = masked_reference_loss(prediction, target, mask)
    assert float(loss) == 4.
    loss.backward()
    valid = mask.bool().unsqueeze(0).expand_as(prediction)
    assert int(valid.sum()) == 168
    assert torch.allclose(prediction.grad[valid], torch.full((168,), 4/168), atol=1e-8, rtol=0)
    assert torch.count_nonzero(prediction.grad[~valid]) == 0
    assert torch.isfinite(prediction.grad).all() and target.grad is None
    # Independently change only ignored coordinates; neither value nor mask may
    # leak through a late multiply-by-zero implementation.
    second = torch.full((4, 8, 8), 2.)
    second[:, :, 7] = 1e9; second[:, 6:, :] = -1e9
    assert float(masked_reference_loss(second, torch.zeros_like(second), mask)) == 4.
    for bad in [torch.zeros(8, 8), torch.ones(8, 7), torch.full((8, 8), .5)]:
        try: masked_reference_loss(second, torch.zeros_like(second), bad)
        except ValueError: pass
        else: raise AssertionError('Invalid mask admitted')
    nonfinite_valid = second.clone(); nonfinite_valid[0, 0, 0] = float('nan')
    try: masked_reference_loss(nonfinite_valid, torch.zeros_like(second), mask)
    except ValueError: pass
    else: raise AssertionError('Nonfinite actual supervised coordinate admitted')
    out = HERE / ('CPU_' + os.environ['SLURM_JOB_ID']); out.mkdir()
    record = dict(status='completed_CPU_masked_objective_fixture', CPU_job=os.environ['SLURM_JOB_ID'],
        completed_utc=datetime.now(timezone.utc).isoformat(), synthetic_prediction_shape=[4, 8, 8],
        valid_coordinates=168, exact_expected_loss=4., padded_eighth_dimension_excluded=True,
        invalid_future_action_timesteps_excluded=True, invalid_NaNs_indexed_before_arithmetic=True,
        valid_student_gradient_correct=True, invalid_student_gradient_zero=True,
        reference_gradient_blocked=True, invalid_masks_and_nonfinite_valid_values_rejected=True,
        real_policy_models_loaded=0, real_policy_updates=0, optimizer_steps=0, GPU_calls=0,
        scored_rollouts=0, Shared_writes=0, actual_training_qualification='not run',
        sources={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in
                 [HERE/'objective.py', Path(__file__), HERE/'CPU.sbatch', HERE/'CONFIG_LOCK.json']})
    (out/'summary.json').write_text(json.dumps(record, indent=2)+'\n')
    print(json.dumps(record), flush=True)


if __name__ == '__main__': main()
