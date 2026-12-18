"""Matched clean-only runs. The weighted arm changes patch weighting only."""
from argparse import ArgumentParser, Namespace
import json
import os
from pathlib import Path
import shutil
import time
import torch

from v6 import train as core
from v6.data import Windows
from v6.storage import link_checkpoint
from v7.runtime import WarmRuntime as BaselineRuntime
from v7.train import optimizer
from v10.runtime import WarmRuntime as TheiaRuntime
from .common import ASSETS, BASE, ROOT, allocation, load_plan, sha, storage_check, write
from .losses import patch_loss, sensitivity_weights, view_groups

ARMS = ['baseline', 'patch', 'relation', 'cross_view', 'temporal_stage', 'weighted']


def previous_method(arm):
    if arm == 'cross_view':
        from v33 import train_revision1 as module
    else:
        from v33 import train as module
    from v33.common import load_plan as load_previous_plan
    module.METHOD = arm
    module.PLAN = load_previous_plan()
    module.EXTRA_WEIGHT = json.loads((ROOT / f'alignment/v33/calibration_{arm}.json').read_text())['weight']
    return module


def build_runtime(out, arm, plan, inference=False):
    if arm == 'baseline':
        runtime = BaselineRuntime(out, 'warm_baseline', 0, inference=inference)
    elif arm in ['relation', 'cross_view', 'temporal_stage']:
        module = previous_method(arm)
        runtime = module.Runtime(out, 'warm_theia', 0, inference=inference)
        runtime.v34_previous_method = module
    else:
        runtime = TheiaRuntime(out, 'warm_theia', 0, inference=inference, alignment_layer=17)
    runtime.v34_arm = arm
    if arm == 'weighted':
        runtime.initialization.update(v34_arm=arm, v34_plan_sha256=plan['identity_sha256'])
    write(Path(out) / 'initialization.json', runtime.initialization)
    return runtime


def update(runtime, data, item, index, opt, weight=.1, diagnostic=False):
    if runtime.v34_arm in ['relation', 'cross_view', 'temporal_stage']:
        return runtime.v34_previous_method.update(runtime, data, item, index, opt, weight, diagnostic)
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    runtime.train_mode()
    opt.zero_grad(set_to_none=True)
    target = runtime.teacher.targets(item, data) if runtime.teacher is not None else None
    features, mapping = runtime.action_conditioning_pass(item['current'], 100000 + index)
    memories = runtime.memories(features, item['current'])
    torch.manual_seed(500000 + index)
    torch.cuda.manual_seed_all(500000 + index)
    action = runtime.action_loss(memories, item)
    alignment = features[17].new_zeros((), dtype=torch.float32)
    uniform_value = 0.
    details = None
    if target is not None:
        uniform = runtime.alignment_loss(features, target, item['future_valid'])
        uniform_value = float(uniform.detach())
        alignment = uniform
        if runtime.v34_arm == 'weighted':
            before = torch.cuda.get_rng_state()
            weights, scores = sensitivity_weights(action, memories)
            assert torch.equal(before, torch.cuda.get_rng_state())
            alignment = patch_loss(runtime, features, target, item['future_valid'], weights)
            details = dict(mean_per_time_view=view_groups(weights).mean(-1).detach().cpu().tolist(),
                           min=float(weights.min()), max=float(weights.max()),
                           detached=True, extra_rng_draws=0)
    total = action + weight * alignment
    assert torch.isfinite(total)
    checks = None
    if diagnostic:
        checks = dict(mapping=mapping, routing=list(runtime.model.action_model.routing_trace),
                      action_H17_gradient_norm=float(torch.autograd.grad(action, features[17], retain_graph=True)[0].float().norm()))
        assert checks['routing'] == list(range(8)) and checks['action_H17_gradient_norm'] > 0
        if target is not None:
            assert not target.requires_grad
            parameter = next(p for p in runtime.model.action_model.parameters() if p.requires_grad)
            assert torch.autograd.grad(alignment, parameter, retain_graph=True, allow_unused=True)[0] is None
            checks['alignment_H17_gradient_norm'] = float(torch.autograd.grad(.1 * alignment, features[17], retain_graph=True)[0].float().norm())
            assert checks['alignment_H17_gradient_norm'] > 0
            checks['teacher_and_weights_loss_only'] = True
    total.backward()
    del features, memories, total, target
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
    return dict(step=index + 1, sample=item['key'], task_index=item['task_index'], episode_index=item['episode_index'],
        action_loss=float(action.detach()), alignment_loss=float(alignment.detach()),
        uniform_alignment_loss=uniform_value, video_loss=video_value, alignment_weight=weight,
        grad_norm=float(norm), seconds=time.perf_counter() - started,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(), diagnostics=checks, weighting=details)


def main():
    parser = ArgumentParser()
    parser.add_argument('--arm', choices=ARMS, required=True)
    parser.add_argument('--phase', choices=['smoke', 'full'], required=True)
    parser.add_argument('--stop-at', type=int, choices=[5000, 10000, 15000, 20000], default=5000)
    args = parser.parse_args()
    plan = load_plan('training_plan.json')
    if args.arm == 'weighted':
        probe = json.loads((BASE / 'probe/result.json').read_text())
        assert probe['status'] == 'completed' and probe['numerical_feasibility']
        assert probe['plan_sha256'] == plan['probe_plan_sha256']
    allocation()
    storage_check(3_000_000_000)
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    total = 16 if args.phase == 'smoke' else args.stop_at
    label = f'{args.arm}_smoke_attempt0' if args.phase == 'smoke' else f'{args.arm}_full_to{total:05d}_attempt0'
    mode = 'warm_baseline' if args.arm == 'baseline' else 'warm_theia'
    destination = BASE / 'outputs' / label / mode / 'seed0'
    if args.phase == 'full':
        admission = json.loads((BASE / f'admission_{args.arm}.json').read_text())
        assert admission['passed'] and admission['plan_sha256'] == plan['identity_sha256']

    def factory(out, unused_mode, seed):
        assert seed == 0 and unused_mode == mode
        runtime = build_runtime(out, args.arm, plan)
        for name, expected in plan['sources'].items():
            source = ROOT / name
            assert sha(source) == expected
            copied = Path(out) / 'source_snapshot_complete' / name
            copied.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, copied)
        assets = ASSETS / 'training_actions' / label
        assets.mkdir(parents=True, exist_ok=True)
        (Path(out) / 'smoke_actions.npy').symlink_to(assets / 'smoke_actions.npy')
        return runtime

    original_validate, original_save, original_write, original_load = core.validate, core.save, core.write, core.load
    validation = Windows('validation')
    indices = list(range(2 * len(validation.episodes))) if args.phase == 'full' else None

    def validate(runtime, data, requested):
        selected = indices if indices is not None else requested
        if args.arm in ['relation', 'cross_view', 'temporal_stage']:
            return runtime.v34_previous_method.validate(runtime, data, selected)
        return original_validate(runtime, data, selected)

    resume = None
    resumed_step = 0
    if args.phase == 'full' and total > 5000:
        previous_step = total - 5000
        previous_out = BASE / 'outputs' / f'{args.arm}_full_to{previous_step:05d}_attempt0' / mode / 'seed0'
        previous_status = json.loads((previous_out / 'status.json').read_text())
        assert previous_status['status'] == 'completed' and previous_status['updates_completed'] == previous_step
        resume = str(previous_out / f'step_{previous_step:05d}_locked.pt')
        resumed_step = previous_step
    elif args.phase == 'full' and args.arm != 'weighted':
        historical = plan['historical_checkpoints'][args.arm]
        assert sha(historical['checkpoint']) == historical['sha256']
        resume = historical['checkpoint']
        resumed_step = 2000

    def load(path, runtime, opt=None):
        state = original_load(path, runtime, opt)
        if str(path) == resume:
            assert state['step'] == resumed_step
            measured = validate(runtime, validation, indices)
            write(destination / f'validation_{resumed_step:05d}.json', measured)
            with (destination / 'validation_curve.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(step=resumed_step, **{k: v for k, v in measured.items() if k != 'samples'})) + '\n')
            write(destination / 'resume_origin.json', dict(checkpoint=resume, sha256=sha(resume),
                strict_parameter_optimizer_rng_restore=True, resumed_step=resumed_step, independent_C0_lineage=True))
        return state

    restored = []
    reference = None
    if args.phase == 'full':
        smoke = BASE / 'outputs' / f'{args.arm}_smoke_attempt0' / mode / 'seed0/updates.jsonl'
        reference = [json.loads(line) for line in smoke.read_text().splitlines()]
    elif args.arm != 'weighted':
        path = plan['historical_training_logs'][args.arm]
        reference = [json.loads(line) for line in Path(path).read_text().splitlines()[:16]]
    fields = ['sample', 'action_loss', 'alignment_loss', 'video_loss', 'grad_norm']

    def checked_update(runtime, data, item, index, opt, weight=.1, diagnostic=False):
        row = update(runtime, data, item, index, opt, weight, diagnostic)
        if reference is not None and index < 16:
            assert all(row[field] == reference[index][field] for field in fields), (index, row, reference[index])
        if index >= total:
            restored.append({field: row[field] for field in fields})
            if len(restored) == 2:
                assert restored[0] == restored[1]
                write(destination / 'all_loss_restore.json', dict(passed=True, fields=restored[0]))
        if args.phase == 'full' and (index + 1) % 1000 == 0 and index + 1 not in [total // 2, total]:
            measured = validate(runtime, validation, indices)
            write(destination / f'validation_{index + 1:05d}.json', measured)
            with (destination / 'validation_curve.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(step=index + 1, **{k: v for k, v in measured.items() if k != 'samples'})) + '\n')
        return row

    def save(path, runtime, opt, step, coverage):
        storage_check(250_000_000)
        size = original_save(path, runtime, opt, step, coverage)
        if step % 1000 == 0 or step == total:
            physical = Path(path).resolve()
            locked = physical.with_name(f'step_{step:05d}_locked.pt')
            if not locked.exists():
                os.link(physical, locked)
                link_checkpoint(Path(path).with_name(locked.name), locked)
        return size

    def accurate_write(path, value):
        if Path(path).name == 'protocol.json':
            value.update(arm=args.arm, phase=args.phase, head_lr=1e-5, video_or_method_lr=1e-5,
                         plan_sha256=plan['identity_sha256'], training_augmentation=None,
                         checkpoint_selection='prelocked 20000 endpoint', segment_stop=total,
                         action_initialization='released C0 native expert with zero residual readers')
            if indices is not None:
                value.update(validation_indices=indices, validation_specs=[validation.spec(i) for i in indices],
                             selection='all 71 validation episodes, 25% and75% windows')
        original_write(path, value)

    core.BASE = BASE
    core.Runtime = factory
    core.optimizer_for = optimizer
    core.update = checked_update
    core.validate = validate
    core.save = save
    core.write = accurate_write
    core.load = load
    core.run(Namespace(label=label, seed=0, updates=total, resume=resume, small_fit=False, weight=.1), mode)
    status = json.loads((destination / 'status.json').read_text())
    assert status['status'] == 'completed'
    if args.phase == 'smoke':
        write(BASE / f'admission_{args.arm}.json', dict(passed=True, plan_sha256=plan['identity_sha256'],
            smoke_status=status, first16_reference_exact=reference is not None, all_loss_restore=True))
    storage_check()


if __name__ == '__main__':
    main()
