"""Explicit video-teacher geometry and train-only statistics; no policy input path."""
import torch
from torch.nn import functional as F


def pool_video_tokens(tokens, frame_count, source_grid, output_grid=8, tubelet=2):
    assert frame_count % tubelet == 0
    batch, length, channels = tokens.shape
    times = frame_count // tubelet
    assert length == times * source_grid**2
    field = tokens.detach().float().reshape(batch, times, source_grid, source_grid, channels).mean(1)
    field = F.adaptive_avg_pool2d(field.permute(0, 3, 1, 2), (output_grid, output_grid))
    return field.permute(0, 2, 3, 1).reshape(batch, output_grid**2, channels)


def fit_standardizer(training_fields, split='train', floor=1e-3):
    assert split == 'train', 'Teacher channel statistics cannot use validation or OOD'
    assert floor > 0
    value = training_fields.detach().double().reshape(-1, training_fields.shape[-1])
    assert bool(torch.isfinite(value).all())
    return dict(mean=value.mean(0).float(), std=value.std(0, unbiased=False).float().clamp_min(floor),
        floor=floor, fitted_split='train', feature_positions=len(value),
        independent_demonstrations='not inferred from feature-position count')


def standardize(field, stats):
    assert stats['fitted_split'] == 'train'
    return (field.detach().float() - stats['mean'].to(field.device)) / stats['std'].to(field.device)


def horizon_targets(current_index, episode_length, endpoint_fields, timeline, stats):
    """endpoint_fields contains separately encoded two-camera fields [B,V,P,D]."""
    schedule = timeline.targets(current_index, episode_length)
    current = standardize(endpoint_fields[current_index], stats)
    targets, validity = [], []
    for group in schedule['horizons']:
        validity.append(group['valid'])
        if group['valid']:
            target = torch.stack([standardize(endpoint_fields[u], stats) for u in group['endpoints']]).mean(0)
        else:
            target = torch.full_like(current, float('nan'))
        targets.append(target)
    valid = torch.tensor(validity, device=current.device, dtype=torch.bool)[None].expand(current.shape[0], -1)
    return current, torch.stack(targets, dim=1), valid
