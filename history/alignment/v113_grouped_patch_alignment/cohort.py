"""Fit a matched alignment/control cohort from a common clean feature cache."""
import hashlib
import math
from pathlib import Path
import statistics
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from v6.checkpoint import rng, restore_rng
from v111_scratch_multilayer_head.training import batch, indices, validate

from .matched_update import adapter_gradient_calibration, apply_update
from .model import ALIGNED_LAYER

ARMS = ('control', 'grouped_patch')


@torch.no_grad()
def cache_rows(runtime, teacher, dataset, selected, *, progress=None):
    """Build the fixed BF16 CPU cache, retaining window and split provenance."""
    seen = set()
    rows = []
    for i, index in enumerate(selected):
        window = dataset.get(index)
        assert window['split'] == dataset.split and window['key'] not in seen
        seen.add(window['key'])
        seed_base = 100000 if dataset.split == 'train' else 900
        features = runtime.features(window['current'], seed_base + index)
        target, target_mask = teacher.targets(window, dataset)
        assert int(target_mask.sum()) == 392 * (1 + bool(window['future_valid'].all()))
        row = dict(features={k: value[0].detach().to(device='cpu', dtype=torch.bfloat16).contiguous()
                             for k, value in features.items()},
                   target=target[0].detach().to(device='cpu', dtype=torch.bfloat16).contiguous(),
                   target_mask=target_mask[0].detach().cpu().contiguous(),
                   actions=torch.from_numpy(window['actions']).clone(),
                   mask=torch.from_numpy(window['action_mask']).clone(),
                   state=torch.from_numpy(window['state']).clone(),
                   sample=window['key'], episode_index=window['episode_index'],
                   index=index, task_index=window['task_index'])
        rows.append(row)
        if progress is not None and ((i + 1) % 100 == 0 or i + 1 == len(selected)):
            progress(dataset.split, i + 1)
    return rows


def cache_identity(rows):
    digest = hashlib.sha256()
    for row in rows:
        digest.update(row['sample'].encode())
        tensors = [row['features'][layer] for layer in (8, 17, 27)]
        tensors.extend(row[name] for name in ('target', 'target_mask', 'actions', 'mask', 'state'))
        for tensor in tensors:
            digest.update(tensor.contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def targets_batch(cache, selected, device):
    target = torch.stack([cache[i]['target'] for i in selected]).to(device)
    mask = torch.stack([cache[i]['target_mask'] for i in selected]).to(device)
    return target, mask


def calibrate(model, training_cache, *, per_task, desired_gradient_ratio):
    device = next(model.parameters()).device
    observations = []
    for task in range(10):
        rows = [i for i, row in enumerate(training_cache) if row['task_index'] == task][:per_task]
        assert len(rows) == per_task
        for i in rows:
            target, mask = targets_batch(training_cache, [i], device)
            m = adapter_gradient_calibration(model, *batch(training_cache, [i], device),
                                             target, mask, seed=1130600 + i)
            observations.append(dict(sample=training_cache[i]['sample'], task_index=task, **m))
    weight = desired_gradient_ratio * statistics.median(row['action_over_patch'] for row in observations)
    assert math.isfinite(weight) and weight > 0 and weight <= 1
    return dict(weight=weight, observations=observations, desired_gradient_ratio=desired_gradient_ratio)


def update_pair(models, optimizers, cache, step_index, *, batch_windows, repeats, alignment_weight):
    assert set(models) == set(optimizers) == set(ARMS)
    device = next(models['control'].parameters()).device
    assert next(models['grouped_patch'].parameters()).device == device
    selected = indices(len(cache), step_index, batch_windows)
    action_inputs = batch(cache, selected, device)
    target, token_mask = targets_batch(cache, selected, device)
    seed = 500000 + step_index
    control = apply_update(models['control'], optimizers['control'], *action_inputs,
                           seed=seed, repeats=repeats)
    grouped = apply_update(models['grouped_patch'], optimizers['grouped_patch'], *action_inputs,
                           seed=seed, repeats=repeats, teacher_targets=target,
                           teacher_mask=token_mask, alignment_weight=alignment_weight)
    return dict(step=step_index + 1, cache_indices=selected, seed=seed,
                control=control, grouped_patch=grouped)


@torch.no_grad()
def validation_pair(models, cache, repeats):
    saved = rng()
    try:
        result = {arm: validate(SimpleNamespace(model=model), cache, dict(action_noise_repeats=repeats))
                  for arm, model in models.items()}
        aligned = models['grouped_patch']
        device = next(aligned.parameters()).device
        values = []
        for i, row in enumerate(cache):
            features = batch(cache, [i], device)[0]
            target, mask = targets_batch(cache, [i], device)
            predicted = aligned.patch_projector(aligned.action_features(features)[ALIGNED_LAYER])
            measured = F.cosine_similarity(predicted.float(), target.float(), dim=-1)
            values.append(dict(sample=row['sample'], episode_index=row['episode_index'], task_index=row['task_index'],
                               current_cosine=float(measured[:, :392].mean()),
                               future_cosine=float(measured[:, 392:].mean()) if bool(mask[:, 392:].all()) else None))
        result['grouped_patch']['teacher_readout'] = values
        return result
    finally:
        restore_rng(saved)
