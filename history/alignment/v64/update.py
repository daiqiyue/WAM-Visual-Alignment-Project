"""Keep action/video FM and point alignment; add a separate attention loss."""
import time
import torch
from v6.checkpoint import rng
from v34.verify_training import same_values
from v50.train import update as point_control_update
from v54.attention import NativeAttentionCapture, KL, teacher_motion
from v63.teacher import precision_flags


def action_readout(runtime, memories, item):
    attention = runtime.model.action_model.native.model.transformer_blocks[14].attn1
    capture = NativeAttentionCapture(attention)
    try:
        with capture.observe():
            action = runtime.action_loss(memories, item)
        record = capture.take()
    finally:
        capture.close()
    assert not capture.handles
    return action, record


def update(runtime, data, item, index, opt, weight=.1, diagnostic=False):
    if runtime.v55_arm == 'point_control':
        # Exact original update, including its graph and gradient clipping.
        return point_control_update(runtime, data, item, index, opt, weight, diagnostic)
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    runtime.train_mode()
    opt.zero_grad(set_to_none=True)
    before = rng()
    target = runtime.teacher.targets(item, data)
    assert same_values(before, rng()) and not target.requires_grad
    features, mapping = runtime.action_conditioning_pass(item['current'], 100000 + index)
    memories = runtime.memories(features, item['current'])
    torch.manual_seed(500000 + index)
    torch.cuda.manual_seed_all(500000 + index)
    action, record = action_readout(runtime, memories, item)
    point = runtime.alignment_loss(features, target, item['future_valid'])
    motion_map, moving = teacher_motion(target)
    valid = moving and bool(item['future_valid'][0])
    flags=precision_flags(); saved=rng()
    motion_map,metadata=runtime.csa_teacher.target(item,data)
    assert same_values(saved,rng()) and flags==precision_flags()
    uniform_map = torch.full_like(motion_map, 1 / 196)
    semantic = KL(record['log_probability'], motion_map)
    uniform = KL(record['log_probability'], uniform_map)
    selected = semantic if runtime.v55_arm == 'motion_attention' else uniform
    selected = selected * float(valid)  # Identical eligibility in both arms.
    coefficient = runtime.v55_attention_weight
    total = action + weight * point + coefficient * selected
    assert torch.isfinite(total)
    checks = None
    if diagnostic:
        video = [p for n, p in runtime.e.transformer.named_parameters() if p.requires_grad and 'lora_' in n]
        head = [p for p in runtime.model.action_model.parameters() if p.requires_grad]
        def norm(loss, parameters):
            grads = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
            values = [g.float().square().sum() for g in grads if g is not None]
            return float(torch.stack(values).sum().sqrt()) if values else 0.
        checks = dict(
            routing=list(runtime.model.action_model.routing_trace), mapping=mapping,
            action_H17_gradient_norm=norm(action, [features[17]]),
            alignment_H17_gradient_norm=norm(weight * point, [features[17]]),
            weighted_alignment_video_LoRA_gradient_norm=norm(weight * point, video),
            weighted_attention_H17_gradient_norm=norm(coefficient * selected, [features[17]]),
            weighted_attention_video_LoRA_gradient_norm=norm(coefficient * selected, video),
            weighted_attention_action_gradient_norm=norm(coefficient * selected, head),
            point_alignment_action_gradient_norm=norm(point, head),
            teacher_RNG_unchanged=True, teacher_future_loss_only=True,
            hooks_removed_before_backward=True, zero_extra_policy_parameters=True)
        assert checks['routing'] == list(range(8))
        assert checks['point_alignment_action_gradient_norm'] == 0
        assert valid
        for name in ['action_H17_gradient_norm', 'alignment_H17_gradient_norm',
                     'weighted_alignment_video_LoRA_gradient_norm',
                     'weighted_attention_H17_gradient_norm',
                     'weighted_attention_video_LoRA_gradient_norm',
                     'weighted_attention_action_gradient_norm']:
            assert checks[name] > 0, name
    contract = {k: v for k, v in record.items() if k != 'log_probability'}
    semantic_value, uniform_value = float(semantic.detach()), float(uniform.detach())
    selected_value = float(selected.detach())
    total.backward()
    del features, memories, total, target, record, semantic, uniform, selected, motion_map, uniform_map
    video_value = None
    if bool(item['future_valid'].all()):
        video = runtime.video_training_pass(item['current'], item['future_rgb'], 110000 + index)
        assert torch.isfinite(video)
        video.backward()
        video_value = float(video.detach())
    norm = torch.nn.utils.clip_grad_norm_([p for p in runtime.model.parameters() if p.requires_grad], 1)
    assert torch.isfinite(norm)
    opt.step()
    torch.cuda.synchronize()
    return dict(step=index + 1, sample=item['key'], task_index=item['task_index'],
                episode_index=item['episode_index'], action_loss=float(action.detach()),
                alignment_loss=float(point.detach()), video_loss=video_value,
                uniform_alignment_loss=float(point.detach()), alignment_weight=weight,
                attention_loss=selected_value, CSA_attention_KL=semantic_value,
                uniform_attention_KL=uniform_value, attention_weight=coefficient,
                attention_target_eligible=valid, attention_contract=contract,
                grad_norm=float(norm), seconds=time.perf_counter() - started,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(), diagnostics=checks)


@torch.no_grad()
def validate(runtime, data, indices):
    from v6.checkpoint import restore_rng
    before = rng()
    runtime.model.eval()
    rows = []
    try:
        for index in indices:
            item = data.get(index)
            features, _ = runtime.action_conditioning_pass(item['current'], 900 + index)
            memories = runtime.memories(features, item['current'])
            torch.manual_seed(900 + index)
            torch.cuda.manual_seed_all(900 + index)
            action, record = action_readout(runtime, memories, item)
            target = runtime.teacher.targets(item, data)
            point = runtime.alignment_loss(features, target, item['future_valid'])
            motion_map, moving = teacher_motion(target)
            valid = moving and bool(item['future_valid'][0])
            flags=precision_flags(); saved=rng()
            motion_map,metadata=runtime.csa_teacher.target(item,data)
            assert same_values(saved,rng()) and flags==precision_flags()
            rows.append(dict(sample=item['key'], task_index=item['task_index'],
                             action_loss=float(action), alignment_loss=float(point),
                             CSA_attention_KL=float(KL(record['log_probability'], motion_map)) if valid else None,
                             uniform_attention_KL=float(KL(record['log_probability'], torch.full_like(motion_map, 1 / 196))) if valid else None,
                             attention_target_eligible=valid,
                             native_context_relative_RMS=record['context_reconstruction_relative_RMS'],
                             native_current_external_mass=record['current_external_mass']))
    finally:
        restore_rng(before)
    result = dict(samples=rows, windows=len(rows), episodes=len({r['sample'].split(':')[0] for r in rows}))
    for field in ['action_loss', 'alignment_loss', 'CSA_attention_KL', 'uniform_attention_KL']:
        values = [r[field] for r in rows if r[field] is not None]
        result['mean_' + field] = sum(values) / len(values) if values else None
    return result
