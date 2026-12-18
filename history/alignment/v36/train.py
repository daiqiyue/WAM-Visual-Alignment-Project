"""Native action/video/patch objectives plus a current semantic readout."""
import time
import torch


def update(runtime, data, item, index, optimizer, weight=.1, diagnostic=False):
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    runtime.train_mode()
    optimizer.zero_grad(set_to_none=True)
    noise = index + runtime.seed * 1000000
    target = runtime.teacher.targets(item, data)
    assert not target.requires_grad
    features, mapping = runtime.action_conditioning_pass(item['current'], 100000 + noise)
    assert not mapping['GT_future_in_condition']
    memories = runtime.memories(features, item['current'])
    torch.manual_seed(500000 + noise)
    torch.cuda.manual_seed_all(500000 + noise)
    action = runtime.action_loss(memories, item)
    alignment = runtime.alignment_loss(features, target, item['future_valid'])
    total = action + weight * alignment
    assert torch.isfinite(total)
    checks = None
    if diagnostic:
        projector_gradients = torch.autograd.grad(action,
            list(runtime.model.alignment_projector.parameters()), retain_graph=True, allow_unused=True)
        assert all(value is None for value in projector_gradients)
        assert not any(p.requires_grad for p in runtime.teacher.model.parameters())
        checks = dict(mapping=mapping, routing=list(runtime.model.action_model.routing_trace),
            current_source=runtime.current_source, semantic_source_detached_from_action_gradient=True,
            label_teacher_frozen=True, alignment_projector_used_as_input=runtime.current_source == 'distilled_current',
            online_current_encoder_used=runtime.current_source == 'online_current')
        assert checks['routing'] == list(range(8))
    total.backward()
    readout_gradients = [p.grad for p in runtime.model.current_semantic_readout.parameters() if p.grad is not None]
    readout_norm = float(torch.sqrt(sum(g.float().square().sum() for g in readout_gradients))) if readout_gradients else 0.
    if runtime.current_source != 'native_probe':
        assert readout_norm > 0
    del features, memories, total
    video_value = None
    if runtime.video_trainable and bool(item['future_valid'].all()):
        video = runtime.video_training_pass(item['current'], item['future_rgb'], 110000 + noise)
        assert torch.isfinite(video)
        video.backward()
        video_value = float(video.detach())
    trainable = [p for p in runtime.model.parameters() if p.requires_grad]
    norm = torch.nn.utils.clip_grad_norm_(trainable, 1)
    assert torch.isfinite(norm)
    if checks is not None:
        checks['readout_action_gradient_norm_before_clip'] = readout_norm
        checks['video_LoRA_gradient_norm'] = float(torch.sqrt(sum(p.grad.float().square().sum()
            for name, p in runtime.e.transformer.named_parameters() if p.requires_grad and p.grad is not None)))
        assert checks['video_LoRA_gradient_norm'] > 0
    optimizer.step()
    torch.cuda.synchronize()
    return dict(step=index + 1, sample=item['key'], task_index=item['task_index'],
        episode_index=item['episode_index'], action_loss=float(action.detach()),
        alignment_loss=float(alignment.detach()), video_loss=video_value, alignment_weight=weight,
        grad_norm=float(norm), readout_gradient_norm=readout_norm,
        seconds=time.perf_counter() - started, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        diagnostics=checks)
