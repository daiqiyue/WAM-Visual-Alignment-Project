"""Same v8 action/video objectives, with frozen clean Theia supervision."""
import time
import numpy as np
import torch
from v6.checkpoint import rng, restore_rng
from v8.augmentation import augment_current
from v8.train import update as original_control_update, validate as original_control_validate


def set_action_noise(noise):
    torch.manual_seed(500000 + noise); torch.cuda.manual_seed_all(500000 + noise)


def update(runtime, data, item, index, optimizer, weight=.1, diagnostic=False):
    if runtime.mode == 'augmentation_only':
        row = original_control_update(runtime, data, item, index, optimizer, weight, diagnostic)
        # Original optimization arithmetic remains the actual v8 function.
        _, row['augmentation'] = augment_current(item['current'], 1200000 + index + runtime.seed * 1000000)
        return row
    assert runtime.mode == 'teacher_anchored'
    started = time.perf_counter(); torch.cuda.reset_peak_memory_stats()
    runtime.train_mode(); optimizer.zero_grad(set_to_none=True)
    noise = index + runtime.seed * 1000000
    teacher_target = runtime.teacher.targets(item, data)
    assert not teacher_target.requires_grad
    augmented, augmeta = augment_current(item['current'], 1200000 + noise)
    features, mapping = runtime.action_conditioning_pass(item['current'], 100000 + noise)
    memories = runtime.memories(features, item['current'])
    set_action_noise(noise); clean = runtime.action_loss(memories, item)
    (.5 * clean).backward()
    del features, memories
    features, augmapping = runtime.action_conditioning_pass(augmented, 100000 + noise)
    memories = runtime.memories(features, augmented)
    set_action_noise(noise); augaction = runtime.action_loss(memories, item)
    alignment = runtime.alignment_loss(features, teacher_target, item['future_valid'])
    total = .5 * augaction + weight * alignment
    assert torch.isfinite(total) and torch.isfinite(clean)
    checks = None
    if diagnostic:
        assert mapping == augmapping
        assert not any(p.requires_grad for p in runtime.teacher.model.parameters())
        ag = torch.autograd.grad(augaction, features[17], retain_graph=True)[0]
        tg = torch.autograd.grad(weight * alignment, features[17], retain_graph=True)[0]
        assert ag.float().norm() > 0 and tg.float().norm() > 0
        video_named = [(n, p) for n, p in runtime.e.transformer.named_parameters()
                       if p.requires_grad and 'lora_' in n]
        teacher_video = torch.autograd.grad(weight * alignment, [p for _, p in video_named],
                                            retain_graph=True, allow_unused=True)
        teacher_nonzero = [n for (n, _), g in zip(video_named, teacher_video)
                           if g is not None and g.float().norm() > 0]
        assert teacher_nonzero, 'Teacher must update the video representation, not only its projector'
        head = next(p for p in runtime.model.action_model.native.parameters() if p.requires_grad)
        assert torch.autograd.grad(alignment, head, retain_graph=True, allow_unused=True)[0] is None
        p = runtime.prepare_current(item['current'], 100000 + noise, 1)
        q = runtime.prepare_current(augmented, 100000 + noise, 1)
        assert torch.equal(p['z'][:, :, 1:], q['z'][:, :, 1:])
        checks = dict(teacher_frozen=True, teacher_target_detached=True,
                      teacher_input='clean original dataset RGB; current/first future; only loss',
                      student_input='perturbed current observation plus same future noise',
                      future_initial_noise_exact=True, action_gradient_H17=float(ag.float().norm()),
                      weighted_alignment_gradient_H17=float(tg.float().norm()),
                      teacher_has_no_direct_action_head_gradient=True, mapping=mapping,
                      teacher_only_video_LoRA_nonzero_parameters=teacher_nonzero,
                      routing=list(runtime.model.action_model.routing_trace), augmentation=augmeta)
        del p, q, ag, tg, teacher_video
    total.backward()
    del features, memories, teacher_target, total
    video_value = None
    if bool(item['future_valid'].all()):
        video = runtime.video_training_pass(item['current'], item['future_rgb'], 110000 + noise)
        assert torch.isfinite(video); video.backward(); video_value = float(video.detach())
    trainable = [p for p in runtime.model.parameters() if p.requires_grad]
    norm = torch.nn.utils.clip_grad_norm_(trainable, 1); assert torch.isfinite(norm)
    if diagnostic:
        video_params = [p for n, p in runtime.e.transformer.named_parameters() if p.requires_grad and 'lora_' in n]
        vg = float(torch.sqrt(sum(p.grad.float().square().sum() for p in video_params if p.grad is not None)))
        assert vg > 0; checks.update(video_LoRA_gradient_norm=vg, gradient_all_trainable=float(norm))
    optimizer.step(); torch.cuda.synchronize()
    return dict(step=index + 1, sample=item['key'], task_index=item['task_index'], episode_index=item['episode_index'],
                action_loss=float((clean.detach() + augaction.detach()) * .5), clean_action_loss=float(clean.detach()),
                augmented_action_loss=float(augaction.detach()), alignment_loss=float(alignment.detach()),
                video_loss=video_value, alignment_weight=weight, grad_norm=float(norm),
                seconds=time.perf_counter() - started, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                diagnostics=checks, augmentation=augmeta)


@torch.no_grad()
def validate(runtime, data, indices):
    if runtime.mode == 'augmentation_only': return original_control_validate(runtime, data, indices)
    before = rng(); runtime.model.eval(); rows = []
    for i in indices:
        item = data.get(i); target = runtime.teacher.targets(item, data)
        features, _ = runtime.action_conditioning_pass(item['current'], 900 + i)
        memories = runtime.memories(features, item['current'])
        torch.manual_seed(900 + i); torch.cuda.manual_seed_all(900 + i)
        clean = float(runtime.action_loss(memories, item))
        clean_alignment = float(runtime.alignment_loss(features, target, item['future_valid']))
        augmented, meta = augment_current(item['current'], 1900000 + i)
        features, _ = runtime.action_conditioning_pass(augmented, 900 + i)
        memories = runtime.memories(features, augmented)
        torch.manual_seed(900 + i); torch.cuda.manual_seed_all(900 + i)
        rows.append(dict(sample=item['key'], task_index=item['task_index'], action_loss=clean,
                         augmented_action_loss=float(runtime.action_loss(memories, item)),
                         alignment_loss=float(runtime.alignment_loss(features, target, item['future_valid'])),
                         clean_alignment_loss=clean_alignment, augmentation=meta))
    restore_rng(before)
    return dict(mean_action_loss=float(np.mean([r['action_loss'] for r in rows])),
                mean_augmented_action_loss=float(np.mean([r['augmented_action_loss'] for r in rows])),
                mean_alignment_loss=float(np.mean([r['alignment_loss'] for r in rows])),
                mean_clean_alignment_loss=float(np.mean([r['clean_alignment_loss'] for r in rows])),
                windows=len(rows), episodes=len({r['sample'].split(':')[0] for r in rows}), samples=rows)
