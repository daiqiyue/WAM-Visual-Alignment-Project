"""Single fixed clean-train calibration; no model update or validation/OOD fitting."""
import json
import os
import numpy as np
import torch
from v6.data import Windows
from v6.checkpoint import rng, restore_rng
from v34 import safe_storage
from .common import BASE, allocation, now, plan, write
from .runtime import Runtime
from .losses import time_view


def norm(values):
    return torch.sqrt(sum(x.float().square().sum() for x in values if x is not None))


def main():
    allocation(); identity = plan(); safe_storage.BASE = BASE; safe_storage.storage_check(1_000_000_000)
    assert not (BASE / 'calibration.json').exists()
    torch.set_num_threads(8); torch.use_deterministic_algorithms(True); torch.backends.cudnn.benchmark = False
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    out = BASE / 'calibration_run'; out.mkdir(exist_ok=False)
    runtime = Runtime(out, calibration=True); data = Windows('train'); rows, scales = [], []
    indices, skipped, index = [], [], 0
    while len(indices) < 20:
        item = data.get(index)
        if not bool(item['future_valid'].all()):
            skipped.append(dict(index=index, sample=item['key'], reason='incomplete future group'))
            index += 1
            continue
        indices.append(index); index += 1
        assert item['split'] == 'train'
        target = time_view(runtime.teacher.targets(item, data))
        scales.append((target[:, 1] - target[:, 0]).square().mean(dim=(-1, -2)).sqrt()[0].cpu().numpy())
    floors = (np.median(np.stack(scales), axis=0) * .1).tolist(); assert all(x > 1e-8 for x in floors)
    runtime.delta_floors = floors
    parameters = tuple(p for n, p in runtime.e.transformer.named_parameters() if p.requires_grad and 'lora_' in n)
    assert parameters
    for i in indices:
        item = data.get(i); runtime.train_mode(); runtime.model.zero_grad(set_to_none=True)
        target = runtime.teacher.targets(item, data)
        features, mapping = runtime.action_conditioning_pass(item['current'], 100000 + i)
        memories = runtime.memories(features, item['current'])
        torch.manual_seed(500000 + i); torch.cuda.manual_seed_all(500000 + i)
        action = runtime.action_loss(memories, item)
        delta, details = runtime.delta_loss(features, target, item['future_valid'])
        ga = torch.autograd.grad(action, parameters, retain_graph=True, allow_unused=True)
        gd = torch.autograd.grad(delta, parameters, allow_unused=True)
        del features, memories, action, delta
        video = runtime.video_training_pass(item['current'], item['future_rgb'], 110000 + i)
        gv = torch.autograd.grad(video, parameters, allow_unused=True)
        combined = [a if v is None else v if a is None else a+v for a, v in zip(ga, gv)]
        main_norm, delta_norm = float(norm(combined)), float(norm(gd))
        assert np.isfinite(main_norm) and np.isfinite(delta_norm) and main_norm > 0 and delta_norm > 0
        weight = .1 * main_norm / delta_norm
        rows.append(dict(index=i, sample=item['key'], episode_index=item['episode_index'], task_index=item['task_index'],
            delta_norm=delta_norm, action_plus_video_norm=main_norm, candidate_weight=weight,
            target_details=details, video_LoRA_parameters=len(parameters)))
        del ga, gd, gv, combined, video
    coefficient = float(np.median([r['candidate_weight'] for r in rows])); assert 0 < coefficient < 1e6
    write(BASE / 'calibration.json', dict(status='completed', utc=now(), job=os.environ['SLURM_JOB_ID'],
        plan_sha256=identity['identity_sha256'], target_RMS_floor_per_camera=floors, coefficient=coefficient,
        target_shared_video_gradient_ratio=.1, calibration_windows=rows,
        selection='first20 absolute train indices with fully valid future, selected without feature/loss/outcome filtering',
        skipped_invalid_future=skipped,
        train_only=True, new_optimizer_updates=0, no_OOD_or_validation_data_used=True,
        interpretation='One median calibration, not a loss-weight sweep. Initial shared-video gradient ratio does not imply later ratios or control benefit.'))


if __name__ == '__main__':
    main()
