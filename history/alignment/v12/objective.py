"""Exact v8 augmentation/action/video FM; align actual action visual reads."""
import time
import numpy as np
import torch
from v6.checkpoint import rng, restore_rng
from v8.augmentation import augment_current
from v8.train import set_action_noise
from .readout import capture, consistency, same_action_noise


def update(runtime, data, item, index, optimizer, weight=.1, diagnostic=False):
    started = time.perf_counter(); torch.cuda.reset_peak_memory_stats(); runtime.train_mode()
    optimizer.zero_grad(set_to_none=True)
    noise = index + runtime.seed * 1000000
    augmented, augmeta = augment_current(item['current'], 1200000 + noise)
    features, mapping = runtime.action_conditioning_pass(item['current'], 100000 + noise)
    memories = runtime.memories(features, item['current'])
    set_action_noise(noise)
    with capture(runtime.model.action_model.native) as clean_read:
        clean = runtime.action_loss(memories, item)
    target = [value.detach() for value in clean_read.values]
    clean_action_input = clean_read.action_inputs[0]
    shapes = clean_read.full_shapes
    del clean_read
    (.5 * clean).backward()
    del features, memories
    features, augmapping = runtime.action_conditioning_pass(augmented, 100000 + noise)
    memories = runtime.memories(features, augmented)
    set_action_noise(noise)
    with capture(runtime.model.action_model.native) as aug_read:
        augaction = runtime.action_loss(memories, item)
    assert same_action_noise(clean_action_input, aug_read.action_inputs[0])
    auxiliary = consistency(aug_read.values, target)
    total = .5 * augaction + weight * auxiliary
    assert torch.isfinite(total) and torch.isfinite(clean)
    checks = None
    if diagnostic:
        assert mapping == augmapping and all(not t.requires_grad for t in target)
        grad = torch.autograd.grad(auxiliary, features[17], retain_graph=True)[0]
        actiongrad = torch.autograd.grad(augaction, features[17], retain_graph=True)[0]
        named = [(n, p) for n, p in runtime.model.action_model.native.named_parameters() if p.requires_grad]
        head_grads = torch.autograd.grad(auxiliary, [p for _, p in named], retain_graph=True, allow_unused=True)
        nonzero = {n: float(g.float().norm()) for (n, _), g in zip(named, head_grads) if g is not None and g.norm() > 0}
        video_named = [(n, p) for n, p in runtime.e.transformer.named_parameters() if p.requires_grad and 'lora_' in n]
        video_grads = torch.autograd.grad(auxiliary, [p for _, p in video_named], retain_graph=True, allow_unused=True)
        video_nonzero = {n: float(g.float().norm()) for (n, _), g in zip(video_named, video_grads) if g is not None and g.norm() > 0}
        assert grad.norm() > 0 and actiongrad.norm() > 0 and nonzero
        assert video_nonzero
        p = runtime.prepare_current(item['current'], 100000 + noise, 1)
        q = runtime.prepare_current(augmented, 100000 + noise, 1)
        assert torch.equal(p['z'][:, :, 1:], q['z'][:, :, 1:])
        checks = dict(routing=list(runtime.model.action_model.routing_trace), mapping=mapping,
            full_attention_output_shapes=shapes, selected_action_readout_shapes=[list(v.shape) for v in target],
            cross_block_ids=aug_read.blocks, unchanged_action_position_ids=aug_read.position_ids[0].tolist(),
            native_attention_dropout_training=runtime.model.action_model.native.model.transformer_blocks[0].final_dropout.training,
            same_noisy_action_input_and_time=True, clean_target_detached=True, future_initial_noise_exact=True,
            auxiliary_gradient_actual_H17=float(grad.float().norm()), action_gradient_actual_H17=float(actiongrad.float().norm()),
            auxiliary_native_action_LoRA_nonzero=nonzero,
            auxiliary_only_video_LoRA_nonzero=video_nonzero,
            weighted_auxiliary_to_action_H17_gradient_ratio=float(weight * grad.float().norm() / (.5 * actiongrad.float().norm())),
            teacher='moving stop-gradient clean student visual reads; no external teacher',
            training_action_input='unchanged native noisy-GT action FM; target is loss-only, never an inference input',
            augmentation=augmeta)
        del p, q, grad, actiongrad, head_grads, video_grads
    total.backward()
    del features, memories, target, total, aug_read, clean_action_input
    video_value = None
    if bool(item['future_valid'].all()):
        video = runtime.video_training_pass(item['current'], item['future_rgb'], 110000 + noise)
        assert torch.isfinite(video); video.backward(); video_value = float(video.detach())
    trainable = [p for p in runtime.model.parameters() if p.requires_grad]
    norm = torch.nn.utils.clip_grad_norm_(trainable, 1)
    assert torch.isfinite(norm)
    if diagnostic:
        checks['gradient_all_trainable'] = float(norm)
        video = [(n, p) for n, p in runtime.e.transformer.named_parameters() if p.requires_grad and 'lora_' in n and p.grad is not None]
        checks['video_LoRA_total_gradient_norm'] = float(torch.sqrt(sum(p.grad.float().square().sum() for _, p in video)))
        assert checks['video_LoRA_total_gradient_norm'] > 0
    optimizer.step(); torch.cuda.synchronize()
    return dict(step=index + 1, sample=item['key'], task_index=item['task_index'], episode_index=item['episode_index'],
        action_loss=float((clean.detach() + augaction.detach()) * .5), clean_action_loss=float(clean.detach()),
        augmented_action_loss=float(augaction.detach()), alignment_loss=float(auxiliary.detach()), video_loss=video_value,
        alignment_weight=weight, grad_norm=float(norm), seconds=time.perf_counter() - started,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(), diagnostics=checks, augmentation=augmeta)


@torch.no_grad()
def validate(runtime, data, indices):
    before = rng(); runtime.model.eval(); rows = []
    try:
        for i in indices:  # Original virtual validation indices, NOT ordinal0..19.
            item = data.get(i)
            features, _ = runtime.action_conditioning_pass(item['current'], 900 + i)
            memories = runtime.memories(features, item['current'])
            torch.manual_seed(900 + i); torch.cuda.manual_seed_all(900 + i)
            with capture(runtime.model.action_model.native) as clean_read:
                clean = float(runtime.action_loss(memories, item))
            target = [v.detach() for v in clean_read.values]
            augmented, augmeta = augment_current(item['current'], 1900000 + i)
            features, _ = runtime.action_conditioning_pass(augmented, 900 + i)
            memories = runtime.memories(features, augmented)
            torch.manual_seed(900 + i); torch.cuda.manual_seed_all(900 + i)
            with capture(runtime.model.action_model.native) as aug_read:
                augmented_loss = float(runtime.action_loss(memories, item))
            assert same_action_noise(clean_read.action_inputs[0], aug_read.action_inputs[0])
            rows.append(dict(sample=item['key'], task_index=item['task_index'], action_loss=clean,
                augmented_action_loss=augmented_loss, alignment_loss=float(consistency(aug_read.values, target)), augmentation=augmeta))
    finally:
        restore_rng(before)
    return dict(mean_action_loss=float(np.mean([r['action_loss'] for r in rows])),
        mean_augmented_action_loss=float(np.mean([r['augmented_action_loss'] for r in rows])),
        mean_alignment_loss=float(np.mean([r['alignment_loss'] for r in rows])), windows=len(rows),
        episodes=len({r['sample'].split(':')[0] for r in rows}), samples=rows)
