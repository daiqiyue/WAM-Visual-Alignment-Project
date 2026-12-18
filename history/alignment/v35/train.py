"""Native cross-view update with an action-prioritized auxiliary correction."""
import time
import torch
from v34.gradient_probe import group_name
from .projection import inner, project_auxiliary


def update(runtime, data, item, index, opt, weight=.1, diagnostic=False, enabled=True):
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    runtime.train_mode()
    opt.zero_grad(set_to_none=True)
    target = runtime.teacher.targets(item, data)
    assert not target.requires_grad
    features, mapping = runtime.action_conditioning_pass(item['current'], 100000 + index)
    memories = runtime.memories(features, item['current'])
    torch.manual_seed(500000 + index)
    torch.cuda.manual_seed_all(500000 + index)
    action = runtime.action_loss(memories, item)
    patch = runtime.alignment_loss(features, target, item['future_valid'])
    method = runtime.v34_previous_method
    additional, details = method.auxiliary(runtime, memories, target, item)
    total = action + weight * patch + method.EXTRA_WEIGHT * additional
    assert torch.isfinite(total)
    shared = [value for name, value in runtime.model.named_parameters()
              if value.requires_grad and group_name(name) == 'video_LoRA']
    action_gradients = torch.autograd.grad(action, shared, retain_graph=True, allow_unused=True)
    auxiliary_gradients = torch.autograd.grad(method.EXTRA_WEIGHT * additional, shared,
                                            retain_graph=True, allow_unused=True)
    cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    projected, coefficient = project_auxiliary(action_gradients, auxiliary_gradients)
    assert torch.equal(cpu_rng, torch.get_rng_state())
    assert torch.equal(cuda_rng, torch.cuda.get_rng_state())
    projection = dict(enabled=enabled, coefficient=coefficient,
        applied_coefficient=min(coefficient, 0.) if enabled else 0.,
        raw_dot_before=float(inner(action_gradients, auxiliary_gradients)),
        raw_dot_after=float(inner(action_gradients, projected)), extra_rng_draws=0,
        shared_parameter_tensors=len(shared))
    del projected, auxiliary_gradients
    total.backward()
    del features, memories, target, total
    video_value = None
    if bool(item['future_valid'].all()):
        video = runtime.video_training_pass(item['current'], item['future_rgb'], 110000 + index)
        assert torch.isfinite(video)
        video.backward()
        video_value = float(video.detach())
    # Preserve native summed backward, then remove the auxiliary negative component.
    # When disabled or nonconflicting, the native gradient buffers remain untouched.
    if projection['applied_coefficient'] < 0:
        for parameter, gradient in zip(shared, action_gradients):
            if gradient is not None:
                assert parameter.grad is not None
                parameter.grad.add_(gradient, alpha=-coefficient)
    del action_gradients
    norm = torch.nn.utils.clip_grad_norm_([p for p in runtime.model.parameters() if p.requires_grad], 1)
    assert torch.isfinite(norm)
    opt.step()
    torch.cuda.synchronize()
    assert not mapping['GT_future_in_condition']
    return dict(step=index + 1, sample=item['key'], task_index=item['task_index'],
        episode_index=item['episode_index'], action_loss=float(action.detach()),
        alignment_loss=float(patch.detach()), auxiliary_loss=float(additional.detach()),
        alignment_weight=weight, auxiliary_weight=method.EXTRA_WEIGHT, video_loss=video_value,
        grad_norm=float(norm), seconds=time.perf_counter() - started,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(), projection=projection,
        diagnostics=dict(mapping=mapping, action_inputs='current observation with future noise slots')
            if diagnostic else None, auxiliary_details=details)
