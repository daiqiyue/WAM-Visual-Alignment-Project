"""Qualification only until explicit review; same warm H17/native training core."""
from argparse import ArgumentParser, Namespace
from pathlib import Path
import hashlib
import json
import os
import shutil
import torch
from v33.common import ROOT, allocation, sha, write
from v34 import safe_storage
from v34.train import update as original_update
from v34.losses import patch_loss, view_groups
from v34.verify_training import same_values
from v36.qualify_training import cpu_copy
from v6 import train as core
from v6.checkpoint import rng, restore_rng
from v6.storage import checkpoint_destination, link_checkpoint
from v7.train import optimizer
from .runtime import BASE, Runtime, plan


def location(arm, stage):
    return BASE / 'outputs' / f'{arm}_{stage}_attempt0/warm_theia/seed0'


def update(runtime, data, item, index, opt, weight=.1, diagnostic=False):
    before = rng()
    weights, details = runtime.loss_weights(item, data)
    assert same_values(before, rng()), 'Loss weights must not change video/action random numbers'
    assert not weights.requires_grad
    groups = view_groups(weights)
    assert torch.equal(groups[:, :, 1], torch.ones_like(groups[:, :, 1]))
    assert torch.allclose(groups.mean(-1), torch.ones_like(groups.mean(-1)), atol=1e-5)
    original = runtime.alignment_loss
    metrics = {}

    def aligned(features, target, valid):
        uniform = original(features, target, valid)
        value = uniform if runtime.motion_arm == 'zero' else patch_loss(runtime, features, target, valid, weights)
        metrics.update(uniform=float(uniform.detach()), weighted=float(value.detach()))
        return value

    runtime.alignment_loss = aligned
    try:
        row = original_update(runtime, data, item, index, opt, weight, diagnostic)
    finally:
        runtime.alignment_loss = original
    row.update(alignment_loss=metrics['weighted'], uniform_alignment_loss=metrics['uniform'], weighting=details)
    if diagnostic:
        row['diagnostics'].update(weight_RNG_unchanged=True, wrist_uniform=True, teacher_future_and_weights_loss_only=True)
    return row


@torch.no_grad()
def validate(runtime, data, indices):
    before = rng(); runtime.model.eval(); rows = []
    try:
        for index in indices:
            item = data.get(index)
            features, _ = runtime.action_conditioning_pass(item['current'], 900 + index)
            memories = runtime.memories(features, item['current'])
            torch.manual_seed(900 + index); torch.cuda.manual_seed_all(900 + index)
            action = runtime.action_loss(memories, item)
            target = runtime.teacher.targets(item, data)
            uniform = runtime.alignment_loss(features, target, item['future_valid'])
            weights, details = runtime.loss_weights(item, data)
            weighted = uniform if runtime.motion_arm == 'zero' else patch_loss(runtime, features, target, item['future_valid'], weights)
            rows.append(dict(sample=item['key'], task_index=item['task_index'], action_loss=float(action),
                alignment_loss=float(weighted), uniform_alignment_loss=float(uniform), weighting=details))
    finally:
        restore_rng(before)
    return dict(samples=rows, windows=len(rows), episodes=len({r['sample'].split(':')[0] for r in rows}),
        **{'mean_' + field: sum(r[field] for r in rows) / len(rows)
            for field in ['action_loss', 'alignment_loss', 'uniform_alignment_loss']})


def main():
    parser = ArgumentParser(); parser.add_argument('--arm', choices=['zero', 'motion'], required=True)
    parser.add_argument('--stage', choices=['smoke16', 'smallfit512'], required=True)
    args = parser.parse_args(); allocation(); identity = plan()
    decision = json.loads((BASE / 'mask_review.json').read_text())
    assert decision['status'] == 'admit_qualification_only' and decision['all20_external_cases_AI_viewed']
    if args.stage == 'smallfit512':
        proof = json.loads((BASE / f'{args.arm}_smoke16_verified.json').read_text())
        assert proof['status'] == 'completed' and proof['teacher_and_loss_weights_not_called_in_inference']
    target = 16 if args.stage == 'smoke16' else 512
    out = location(args.arm, args.stage); assert not out.exists()
    safe_storage.BASE = BASE; safe_storage.storage_check(3_000_000_000)
    torch.set_num_threads(8); torch.use_deterministic_algorithms(True); torch.backends.cudnn.benchmark = False
    original_save, original_load, original_write = core.save, core.load, core.write
    core.BASE = BASE; core.optimizer_for = optimizer
    captures = []
    reference = [json.loads(x) for x in Path(identity['uniform_control_prefix']).read_text().splitlines()[:16]]
    assert len(reference) == 16

    def factory(destination, mode, seed):
        assert Path(destination) == out and mode == 'warm_theia' and seed == 0
        runtime = Runtime(destination, mode, seed, arm=args.arm)
        for name in identity['sources']:
            copied = out / 'source_snapshot_complete' / name
            copied.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(ROOT / name, copied)
        physical = checkpoint_destination(out / 'smoke_actions.npy')
        (out / 'smoke_actions.npy').symlink_to(physical)
        predict = runtime.predict_action

        def label_free(current, seed):
            labels, weighting = runtime.teacher.targets, runtime.loss_weights
            def forbidden(*_args, **_kwargs):
                raise AssertionError('GT future/teacher/loss weights called by actor inference')
            runtime.teacher.targets = forbidden; runtime.loss_weights = forbidden
            try:
                result = predict(current, seed)
            finally:
                runtime.teacher.targets = labels; runtime.loss_weights = weighting
            write(out / 'label_free_inference.json', dict(passed=True, teacher_and_loss_weights_not_called=True))
            return result
        runtime.predict_action = label_free
        return runtime

    def checked_update(runtime, data, item, index, opt, weight=.1, diagnostic=False):
        row = update(runtime, data, item, index, opt, weight, diagnostic)
        if args.arm == 'zero' and args.stage == 'smoke16' and index < 16:
            fields = ['sample', 'action_loss', 'alignment_loss', 'video_loss', 'grad_norm']
            assert {k: row[k] for k in fields} == {k: reference[index][k] for k in fields}, index
            if index == 15: write(out / 'uniform_prefix_exact.json', dict(passed=True, updates=16, source=identity['uniform_control_prefix']))
        if index >= target:
            captures.append(dict(row={k: row[k] for k in ['sample', 'action_loss', 'alignment_loss', 'uniform_alignment_loss', 'video_loss', 'grad_norm']},
                optimizer=cpu_copy(opt.state_dict()), rng=cpu_copy(rng())))
            if len(captures) == 2:
                assert same_values(captures[0], captures[1])
                write(out / 'all_state_restore.json', dict(passed=True, optimizer_RNG_nextupdate_exact=True, parameters_exact_in_core=True))
        return row

    def save(path, runtime, opt, step, coverage):
        safe_storage.storage_check(1_000_000_000)
        return original_save(path, runtime, opt, step, coverage)

    def load(path, runtime, opt=None):
        state = original_load(path, runtime, opt)
        assert opt is not None and Path(path).absolute() == (out / 'latest.pt').absolute()
        assert state['step'] == target
        return state

    def measured_write(path, value):
        if path.name == 'protocol.json':
            value.update(v45_plan_sha256=identity['identity_sha256'], head_lr=1e-5, video_or_method_lr=1e-5,
                arm=args.arm, only_change='loss spatial weights external only', augmentation=None,
                source='clean LIBERO10 only', batch_size=1, accumulation=1, main_training_not_admitted=True)
        original_write(path, value)

    core.Runtime, core.update, core.validate = factory, checked_update, validate
    core.save, core.load, core.write = save, load, measured_write
    core.run(Namespace(label=out.parents[1].name, seed=0, updates=target, resume=None,
        small_fit=args.stage == 'smallfit512', weight=.1), 'warm_theia')
    assert json.loads((out / 'all_state_restore.json').read_text())['passed']
    physical = (out / 'latest.pt').resolve(); locked = physical.with_name(f'step_{target:05d}_locked.pt')
    assert not locked.exists(); os.link(physical, locked); link_checkpoint(out / locked.name, locked)
    write(out / 'locked_endpoint.json', dict(status='completed', step=target, checkpoint=str(locked), sha256=sha(locked)))


if __name__ == '__main__':
    main()
