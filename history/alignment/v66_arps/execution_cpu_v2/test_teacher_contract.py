"""CPU native VJEPA2 dynamic four-frame contract, random reduced-size weights only."""
import json
import os
from pathlib import Path
import torch
from transformers import VJEPA2Config, VJEPA2Model
from ..teacher_fields import pool_video_tokens, fit_standardizer, horizon_targets
from ..temporal import TargetTimeline


def main():
    torch.set_num_threads(2)
    torch.manual_seed(66)
    config = VJEPA2Config(image_size=32, crop_size=32, frames_per_clip=64,
        hidden_size=256, num_hidden_layers=1, num_attention_heads=4,
        patch_size=16, tubelet_size=2, pred_hidden_size=256,
        pred_num_hidden_layers=1, pred_num_attention_heads=4)
    model = VJEPA2Model(config).eval().requires_grad_(False)
    # The pretrained config says 64 frames; teacher endpoints require four actual frames.
    clips = torch.randn(2, 4, 3, 32, 32)
    with torch.no_grad():
        tokens = model.get_vision_features(clips)
    assert tokens.shape == (2, 8, 256), tokens.shape
    field = pool_video_tokens(tokens, 4, source_grid=2, output_grid=2)
    assert field.shape == (2, 4, 256) and not field.requires_grad
    reference = tokens.reshape(2, 2, 2, 2, 256).mean(1).reshape(2, 4, 256)
    assert torch.equal(field, reference)
    sample = torch.randn(3, 2, 4, 32, requires_grad=True)
    stats = fit_standardizer(sample)
    assert not stats['mean'].requires_grad and not stats['std'].requires_grad
    endpoints = {i: torch.full((1, 2, 4, 32), float(i)) for i in range(20)}
    identity = dict(mean=torch.zeros(32), std=torch.ones(32), fitted_split='train')
    current, future, valid = horizon_targets(0, 20, endpoints, TargetTimeline(), identity)
    assert bool((current == 0).all()) and bool((future[:, 0] == 5).all()) and bool((future[:, 1] == 13).all())
    assert bool(valid.all())
    _, future, valid = horizon_targets(4, 20, endpoints, TargetTimeline(), identity)
    assert valid.tolist() == [[True, False]] and bool(future[:, 1].isnan().all())
    try: fit_standardizer(sample, split='validation')
    except AssertionError: pass
    else: raise AssertionError('validation statistics leakage')
    result = dict(status='completed', CPU_job=os.environ.get('SLURM_JOB_ID'),
        actual_backend='installed Transformers VJEPA2Model reduced random configuration',
        configured_frames=64, actual_input_frames=4, native_output_shape=list(tokens.shape),
        temporal_pooling_exact=True, camera_axes_separate=True, train_only_statistics=True,
        horizon_group_means_and_episode_end_masks_exact=True,
        pretrained_teacher_weights_test='not run', GPU_test='not run', new_rollouts=0)
    (Path(__file__).parent / 'teacher_contract_completed.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))


if __name__ == '__main__': main()
