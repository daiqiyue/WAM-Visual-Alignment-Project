"""Independent C0 runs sharing the existing Theia-H17 action/video objective."""
from argparse import ArgumentParser, Namespace
import inspect
import json
import os
from pathlib import Path
import random
import shutil
import time
import numpy as np
import torch

from v6 import train as core
from v6.checkpoint import rng, restore_rng
from v6.data import Windows
from v6.storage import link_checkpoint
from v7.train import optimizer
from v10.runtime import WarmRuntime
from . import losses
from .cross_view_soft import cross_view as soft_cross_view
from .common import BASE, ROOT, METHODS, allocation, load_plan, sha, storage_check, write
from .temporal import TemporalBank

METHOD = None
PHASE = None
PLAN = None
EXTRA_WEIGHT = 0.0


class Runtime(WarmRuntime):
    def __init__(self, out, mode, seed=0, inference=False):
        super().__init__(out, mode, seed, inference=inference, alignment_layer=17)
        self.v33_method = METHOD
        self.stage_bank = TemporalBank() if METHOD == 'temporal_stage' and not inference else None
        self.initialization.update(v33_method=METHOD, v33_plan=PLAN['identity_sha256'])
        self.initialization.update(v33_cross_view_revision=1, revision_sources={name: sha(BASE / name) for name in ['train_revision1.py', 'cross_view_soft.py']})
        write(Path(out) / 'initialization.json', self.initialization)


def auxiliary(runtime, memories, target, item):
    if runtime.v33_method == 'relation':
        return losses.relations(memories, target)
    if runtime.v33_method == 'cross_view':
        return soft_cross_view(memories, target)
    return losses.temporal_stage(runtime, memories, item, runtime.stage_bank)


def norm(values):
    return torch.sqrt(sum(value.float().square().sum() for value in values if value is not None))


def update(runtime, data, item, index, opt, weight=0.1, diagnostic=False):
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
    additional, details = auxiliary(runtime, memories, target, item)
    total = action + weight * patch + EXTRA_WEIGHT * additional
    assert torch.isfinite(total)
    checks = None
    if diagnostic:
        parameters = [(name, parameter) for name, parameter in runtime.model.named_parameters() if parameter.requires_grad]
        gradients = torch.autograd.grad(additional, [p for _, p in parameters], retain_graph=True, allow_unused=True)
        groups = {'video_LoRA': [], 'reader': [], 'action_LoRA': [], 'projector': []}
        for (name, _), gradient in zip(parameters, gradients):
            if 'action_model.bridge.' in name:
                group = 'reader'
            elif name.startswith('action_model.'):
                group = 'action_LoRA'
            elif name.startswith('alignment_projector.'):
                group = 'projector'
            else:
                group = 'video_LoRA'
            if gradient is not None:
                groups[group].append(gradient)
        gradient_norms = {name: float(norm(values)) if values else 0.0 for name, values in groups.items()}
        if METHOD != 'cross_view' or details['matches']:
            assert gradient_norms['video_LoRA'] > 0 and gradient_norms['reader'] > 0
        assert gradient_norms['action_LoRA'] == 0
        checks = dict(auxiliary_gradients=gradient_norms, actual_actor_memories_supervised=True,
                      teacher_requires_grad=False, action_inputs='CurrentObservation only', mapping=mapping)
    total.backward()
    del features, memories, target, total
    video_value = None
    if bool(item['future_valid'].all()):
        video = runtime.video_training_pass(item['current'], item['future_rgb'], 110000 + index)
        assert torch.isfinite(video)
        video.backward()
        video_value = float(video.detach())
    gradient = torch.nn.utils.clip_grad_norm_([p for p in runtime.model.parameters() if p.requires_grad], 1)
    assert torch.isfinite(gradient)
    opt.step()
    torch.cuda.synchronize()
    return dict(step=index + 1, sample=item['key'], task_index=item['task_index'], episode_index=item['episode_index'],
        action_loss=float(action.detach()), alignment_loss=float(patch.detach()), auxiliary_loss=float(additional.detach()),
        alignment_weight=weight, auxiliary_weight=EXTRA_WEIGHT, video_loss=video_value,
        grad_norm=float(gradient), seconds=time.perf_counter() - started,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(), diagnostics=checks, auxiliary_details=details)


@torch.no_grad()
def validate(runtime, data, indices):
    saved = rng()
    runtime.model.eval()
    rows = []
    try:
        for index in indices:
            item = data.get(index)
            target = runtime.teacher.targets(item, data)
            features, _ = runtime.action_conditioning_pass(item['current'], 900 + index)
            memories = runtime.memories(features, item['current'])
            torch.manual_seed(900 + index)
            torch.cuda.manual_seed_all(900 + index)
            action = runtime.action_loss(memories, item)
            patch = runtime.alignment_loss(features, target, item['future_valid'])
            additional, details = auxiliary(runtime, memories, target, item)
            rows.append(dict(sample=item['key'], task_index=item['task_index'], action_loss=float(action),
                             alignment_loss=float(patch), auxiliary_loss=float(additional), auxiliary_details=details))
    finally:
        restore_rng(saved)
    result = {'mean_' + field: float(np.mean([row[field] for row in rows]))
              for field in ['action_loss', 'alignment_loss', 'auxiliary_loss']}
    result.update(samples=rows, windows=len(rows), episodes=len({r['sample'].split(':')[0] for r in rows}))
    return result


def calibrate(runtime):
    saved = rng()
    data = Windows('train')
    rows = []
    try:
        runtime.train_mode()
        for index in range(20):
            item = data.get(index)
            target = runtime.teacher.targets(item, data)
            features, _ = runtime.action_conditioning_pass(item['current'], 100000 + index)
            memories = runtime.memories(features, item['current'])
            torch.manual_seed(500000 + index)
            torch.cuda.manual_seed_all(500000 + index)
            action = runtime.action_loss(memories, item)
            extra, details = auxiliary(runtime, memories, target, item)
            action_norm = float(norm(torch.autograd.grad(action, memories, retain_graph=True)))
            extra_norm = float(norm(torch.autograd.grad(extra, memories, allow_unused=True)))
            rows.append(dict(sample=item['key'], action_gradient=action_norm, auxiliary_gradient=extra_norm, details=details))
            del features, memories, action, extra, target
    finally:
        restore_rng(saved)
    usable = [0.05 * row['action_gradient'] / row['auxiliary_gradient'] for row in rows if row['auxiliary_gradient'] > 1e-12]
    assert len(usable) >= 10, ('Insufficient nonzero supervision on fixed train calibration windows', rows)
    return dict(method=METHOD, weight=float(np.median(usable)), ratio_target=0.05, rows=rows,
                calibration_data='first 20 training windows only', no_optimizer_updates=True)


def main():
    global METHOD, PHASE, PLAN, EXTRA_WEIGHT
    parser = ArgumentParser()
    parser.add_argument('--method', choices=METHODS, required=True)
    parser.add_argument('--phase', choices=['zero', 'smoke', 'full'], required=True)
    args = parser.parse_args()
    assert args.method == 'cross_view'
    METHOD, PHASE = args.method, args.phase
    PLAN = load_plan()
    allocation()
    storage_check(2_000_000_000)
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    random.seed(0)
    np.random.seed(0)
    total = 2000 if PHASE == 'full' else 16
    label = f'{METHOD}_{PHASE}_attempt1'
    destination = BASE / 'outputs' / label / 'warm_theia/seed0'
    calibration_path = BASE / f'calibration_{METHOD}.json'

    def factory(out, mode, seed):
        global EXTRA_WEIGHT
        runtime = Runtime(out, mode, seed)
        if PHASE == 'smoke':
            calibration = calibrate(runtime)
            assert not calibration_path.exists()
            write(calibration_path, calibration)
            EXTRA_WEIGHT = calibration['weight']
        elif PHASE == 'full':
            admission = json.loads((BASE / f'admission_{METHOD}.json').read_text())
            assert admission['passed'] and admission['plan_sha256'] == PLAN['identity_sha256']
            EXTRA_WEIGHT = json.loads(calibration_path.read_text())['weight']
        else:
            EXTRA_WEIGHT = 0.0
        source_hashes = dict(PLAN['sources'])
        source_hashes.update({str((BASE / name).relative_to(ROOT)): sha(BASE / name) for name in ['train_revision1.py', 'cross_view_soft.py']})
        for name, expected in source_hashes.items():
            source = ROOT / name
            assert sha(source) == expected
            target = Path(out) / 'source_snapshot_complete' / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        from .common import ASSETS
        assets = ASSETS / 'training_actions' / label
        assets.mkdir(parents=True, exist_ok=True)
        (Path(out) / 'smoke_actions.npy').symlink_to(assets / 'smoke_actions.npy')
        return runtime

    original_save = core.save
    original_write = core.write
    restored = []
    reference = None
    if PHASE == 'zero':
        path = ROOT / 'alignment/v10/outputs/H17_full2000_attempt0/warm_theia/seed0/updates.jsonl'
        reference = [json.loads(line) for line in path.read_text().splitlines()[:16]]
    elif PHASE == 'full':
        path = BASE / 'outputs' / f'{METHOD}_smoke_attempt1/warm_theia/seed0/updates.jsonl'
        reference = [json.loads(line) for line in path.read_text().splitlines()]
    equality_fields = ['sample', 'action_loss', 'alignment_loss', 'video_loss', 'grad_norm']

    def checked_update(runtime, data, item, index, opt, weight=0.1, diagnostic=False):
        row = update(runtime, data, item, index, opt, weight, diagnostic)
        if reference is not None and index < 16:
            assert all(row[field] == reference[index][field] for field in equality_fields), (index, row, reference[index])
        if index >= total:
            values = {field: row[field] for field in equality_fields + ['auxiliary_loss']}
            restored.append(values)
            if len(restored) == 2:
                assert restored[0] == restored[1]
                write(destination / 'all_loss_restore.json', dict(passed=True, values=values))
        if PHASE == 'full' and index + 1 in [500, 1500]:
            validation = Windows('validation')
            indices = []
            for task in range(10):
                position = next(i for i, episode in enumerate(validation.episodes) if episode['task_index'] == task)
                indices.extend([2 * position, 2 * position + 1])
            measured = validate(runtime, validation, indices)
            write(destination / f'validation_{index + 1:05d}.json', measured)
            with (destination / 'validation_curve.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(step=index + 1, **{k: v for k, v in measured.items() if k != 'samples'})) + '\n')
        return row

    def save(path, runtime, opt, step, coverage):
        storage_check(200_000_000)
        size = original_save(path, runtime, opt, step, coverage)
        if step in [500, 1000, total]:
            physical = Path(path).resolve()
            locked = physical.with_name(f'step_{step:05d}_locked.pt')
            if not locked.exists():
                os.link(physical, locked)
                link_checkpoint(Path(path).with_name(locked.name), locked)
        return size

    def accurate_write(path, value):
        if Path(path).name == 'protocol.json':
            value.update(method=METHOD, phase=PHASE, training_augmentation=None, head_lr=1e-5,
                         auxiliary_weight=EXTRA_WEIGHT, action_initialization='released C0 native action expert',
                         teacher_alignment_layer=17, fixed_endpoint=total, plan_sha256=PLAN['identity_sha256'])
        original_write(path, value)

    core.BASE = BASE
    core.Runtime = factory
    core.optimizer_for = optimizer
    core.update = checked_update
    core.validate = validate
    core.save = save
    core.write = accurate_write
    core.run(Namespace(label=label, seed=0, updates=total, resume=None, small_fit=False, weight=0.1), 'warm_theia')
    status = json.loads((destination / 'status.json').read_text())
    assert status['status'] == 'completed'
    if PHASE == 'smoke':
        write(BASE / f'admission_{METHOD}.json', dict(passed=True, plan_sha256=PLAN['identity_sha256'],
              checkpoint=str(destination / 'step_00016_locked.pt'), status=status,
              calibration=calibration_path.name, all_loss_restore=True))
    storage_check()


if __name__ == '__main__':
    main()
