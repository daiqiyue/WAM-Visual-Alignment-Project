"""Matched optimizer updates for grouped H17 alignment and its control."""
import math

import torch


def _device_rngs(tensor):
    return [tensor.device.index] if tensor.device.type == 'cuda' else []


def _seed(tensor, seed):
    torch.random.default_generator.manual_seed(seed)
    if tensor.device.type == 'cuda':
        with torch.cuda.device(tensor.device):
            torch.cuda.manual_seed(seed)


def apply_update(model, optimizer, features, actions, action_mask, state, *, seed, repeats=4,
                 teacher_targets=None, teacher_mask=None, alignment_weight=0.0):
    if not math.isfinite(alignment_weight) or alignment_weight < 0:
        raise ValueError('alignment_weight must be finite and nonnegative')
    if (teacher_targets is None) != (teacher_mask is None):
        raise ValueError('teacher targets and their validity mask must be supplied together')
    if (alignment_weight > 0) != (teacher_targets is not None):
        raise ValueError('Only the alignment arm should receive teacher targets')
    model.train()
    optimizer.zero_grad(set_to_none=True)
    with torch.random.fork_rng(devices=_device_rngs(actions)):
        _seed(actions, seed)
        with torch.autocast('cuda', torch.bfloat16, enabled=actions.device.type == 'cuda'):
            action_loss, patch_loss = model.training_losses(
                features, actions, action_mask, state, repeats=repeats,
                targets=teacher_targets, token_mask=teacher_mask)
            loss = action_loss if patch_loss is None else action_loss + alignment_weight * patch_loss
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite objective')
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
    return dict(action_FM=float(action_loss.detach()),
                patch_loss=None if patch_loss is None else float(patch_loss.detach()),
                gradient_norm=float(grad_norm.detach()), seed=seed)


def adapter_gradient_calibration(model, features, actions, action_mask, state, target, token_mask, seed):
    """Measure the two unweighted gradients at the same policy adapter tensor."""
    weight = model.video_adapter_up.weight
    prior_mode = model.training
    try:
        model.train()
        with torch.random.fork_rng(devices=_device_rngs(actions)):
            _seed(actions, seed)
            with torch.autocast('cuda', torch.bfloat16, enabled=actions.device.type == 'cuda'):
                fm, patch = model.training_losses(features, actions, action_mask, state,
                                                 targets=target, token_mask=token_mask)
            action_grad, = torch.autograd.grad(fm, weight, retain_graph=True)
            patch_grad, = torch.autograd.grad(patch, weight)
        action_norm = float(action_grad.float().norm())
        patch_norm = float(patch_grad.float().norm())
        if not all(math.isfinite(value) and value > 0 for value in (action_norm, patch_norm)):
            raise RuntimeError('The action-facing adapter must receive both gradients for calibration')
        return dict(action_gradient_norm=action_norm, patch_gradient_norm=patch_norm,
                    action_over_patch=action_norm / patch_norm)
    finally:
        model.train(prior_mode)
