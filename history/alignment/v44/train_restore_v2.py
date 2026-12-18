"""One additional loss on the verified warm Theia action/video training path."""
from argparse import ArgumentParser, Namespace
import json
import os
from pathlib import Path
import shutil
import torch
from v6 import train as core
from v6.checkpoint import rng, restore_rng
from v6.data import Windows
from v6.storage import checkpoint_destination, link_checkpoint
from v7.train import optimizer
from v34.train import update as original_update
from v34 import safe_storage
from v34.verify_training import same_values
from v36.qualify_training import cpu_copy
from .common import BASE, ROOT, MODE, allocation, now, plan, location, sha, write
from .runtime import Runtime
from .restore_contract_v2 import location, check_restore


def update(runtime, data, item, index, opt, weight=.1, diagnostic=False):
    saved_loss = runtime.alignment_loss; metrics = {}

    def combined(features, target, future_valid):
        patch = saved_loss(features, target, future_valid)
        delta, details = runtime.delta_loss(features, target, future_valid)
        metrics.update(patch=float(patch.detach()), delta=float(delta.detach()), details=details)
        if diagnostic and bool(future_valid[0]):
            video = tuple(p for n, p in runtime.e.transformer.named_parameters() if p.requires_grad and 'lora_' in n)
            grad = torch.autograd.grad(delta, video, retain_graph=True, allow_unused=True)
            norm = float(torch.sqrt(sum(g.float().square().sum() for g in grad if g is not None)))
            assert norm > 0
            head = next(p for p in runtime.model.action_model.parameters() if p.requires_grad)
            assert torch.autograd.grad(delta, head, retain_graph=True, allow_unused=True)[0] is None
            metrics['delta_video_gradient_norm'] = norm
        return patch if runtime.delta_weight == 0 else patch + (runtime.delta_weight / .1) * delta

    runtime.alignment_loss = combined
    try:
        row = original_update(runtime, data, item, index, opt, weight, diagnostic)
    finally:
        runtime.alignment_loss = saved_loss
    row.update(alignment_loss=metrics['patch'], uniform_alignment_loss=metrics['patch'],
        delta_loss=metrics['delta'], zero_change_loss=metrics['details']['zero_change_MSE'],
        delta_weight=runtime.delta_weight, delta_details=metrics['details'])
    if diagnostic:
        row['diagnostics'].update(delta_video_gradient_norm=metrics.get('delta_video_gradient_norm'),
            teacher_real_future_loss_only=True, extra_modules=False, delta_action_LoRA_gradient_is_None=True)
    return row


@torch.no_grad()
def validate(runtime, data, indices):
    before = rng(); runtime.model.eval(); rows = []
    try:
        for i in indices:
            item = data.get(i)
            features, _ = runtime.action_conditioning_pass(item['current'], 900 + i)
            memories = runtime.memories(features, item['current'])
            torch.manual_seed(900 + i); torch.cuda.manual_seed_all(900 + i)
            action = runtime.action_loss(memories, item)
            target = runtime.teacher.targets(item, data)
            patch = runtime.alignment_loss(features, target, item['future_valid'])
            delta, details = runtime.delta_loss(features, target, item['future_valid'])
            rows.append(dict(sample=item['key'], task_index=item['task_index'], action_loss=float(action),
                alignment_loss=float(patch), delta_loss=float(delta), zero_change_loss=details['zero_change_MSE'],
                delta_details=details))
    finally:
        restore_rng(before)
    value = {'mean_' + field: sum(r[field] for r in rows)/len(rows)
        for field in ['action_loss', 'alignment_loss', 'delta_loss', 'zero_change_loss']}
    value.update(samples=rows, windows=len(rows), episodes=len({r['sample'].split(':')[0] for r in rows}))
    return value


def main():
    parser = ArgumentParser()
    parser.add_argument('--arm', choices=['zero', 'delta'], required=True)
    parser.add_argument('--stage', choices=['smoke16', 'smallfit512', 'full5000', 'full10000', 'full15000', 'full20000'], required=True)
    args = parser.parse_args(); allocation(); identity = plan()
    calibration = json.loads((BASE / 'calibration.json').read_text())
    assert calibration['status'] == 'completed' and calibration['plan_sha256'] == identity['identity_sha256']
    small = args.stage == 'smallfit512'
    full = args.stage.startswith('full')
    target = int(args.stage[4:]) if full else 512 if small else 16
    assert args.arm == 'delta' or args.stage == 'smoke16'
    start = target - 5000 if full else 0
    if full:
        assert json.loads((BASE / 'qualification_verified.json').read_text())['status'] == 'completed'
    if full and start:
        proof = json.loads((BASE / f'endpoint_{start}_verified.json').read_text())
        assert proof['status'] == 'completed'; resume = Path(proof['checkpoint'])
        assert sha(resume) == proof['checkpoint_sha256']
    else:
        resume = None
    out = location(args.arm, args.stage); assert not out.exists()
    torch.set_num_threads(8); torch.use_deterministic_algorithms(True); torch.backends.cudnn.benchmark = False
    safe_storage.BASE = BASE; safe_storage.storage_check(5_000_000_000)
    original_save, original_load, original_write = core.save, core.load, core.write
    core.BASE = BASE; core.optimizer_for = optimizer
    saved_steps, restores = {}, []
    fields = ['sample', 'action_loss', 'alignment_loss', 'video_loss', 'grad_norm']
    reference = None
    if args.arm == 'zero':
        reference = [json.loads(x) for x in Path(identity['zero_prefix_source']).read_text().splitlines()[:16]]
    elif full and start == 0:
        reference = [json.loads(x) for x in (location('delta', 'smoke16') / 'updates.jsonl').read_text().splitlines()]
    if reference is not None: assert len(reference) == 16

    def factory(destination, mode, seed):
        assert mode == MODE and seed == 0 and Path(destination) == out
        runtime = Runtime(destination, mode, seed, arm=args.arm)
        runtime.delta_weight = 0. if args.arm == 'zero' else calibration['coefficient']
        assert runtime.initial_head_sha256 == identity['initial_action_and_bridge_sha256']
        import hashlib
        checksum = hashlib.sha256(); count = 0
        for name, parameter in runtime.model.named_parameters():
            if parameter.requires_grad:
                checksum.update(name.encode()); checksum.update(str(parameter.dtype).encode())
                checksum.update(str(tuple(parameter.shape)).encode())
                checksum.update(parameter.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()); count += 1
        write(out / 'initial_trainable_identity.json', dict(sha256=checksum.hexdigest(), tensors=count,
            native_actor_and_bridge_sha256=runtime.initial_head_sha256, independent_C0=True))
        predict = runtime.predict_action

        def without_teacher(current, action_seed):
            targets = runtime.teacher.targets
            def forbidden(*_args, **_kwargs):
                raise AssertionError('Loss-only teacher called during policy execution')
            runtime.teacher.targets = forbidden
            try: value = predict(current, action_seed)
            finally: runtime.teacher.targets = targets
            write(out / 'inference_no_label_teacher.json', dict(passed=True, actual_native_sampler=True, teacher_never_called=True))
            return value
        runtime.predict_action = without_teacher
        for name in identity['sources']:
            target_path = out / 'source_snapshot_complete' / name
            target_path.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(ROOT / name, target_path)
        physical = checkpoint_destination(out / 'smoke_actions.npy'); (out / 'smoke_actions.npy').symlink_to(physical)
        return runtime

    def save(path, runtime, opt, step, coverage):
        if step != target and step % 1000: return 0
        if step in saved_steps:
            assert same_values(rng(), saved_steps[step]['rng']); return saved_steps[step]['size']
        safe_storage.storage_check(1_000_000_000)
        size = original_save(path, runtime, opt, step, coverage)
        saved_steps[step] = dict(size=size, rng=cpu_copy(rng())); return size

    def load(path, runtime, opt=None):
        state = original_load(path, runtime, opt)
        phase = check_restore(path, state['step'], opt, start=start, target=target, resume=resume, out=out)
        if phase == 'external_resume':
            assert not (out / 'resume_origin.json').exists()
            write(out / 'resume_origin.json', dict(step=start, checkpoint=str(path), sha256=sha(path), optimizer_RNG_restored=True))
        with (out / 'checkpoint_restore_events.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(phase=phase, step=state['step'], checkpoint=str(path), optimizer_RNG_restored=True)) + '\n')
        return state

    def checked_update(runtime, data, item, index, opt, weight=.1, diagnostic=False):
        if index % 1000 == 0: safe_storage.storage_check(5_000_000_000)
        row = update(runtime, data, item, index, opt, weight, diagnostic)
        if reference is not None and index < 16:
            assert {k: row[k] for k in fields} == {k: reference[index][k] for k in fields}, (index, row, reference[index])
            if index == 15: write(out / 'prefix_exact.json', dict(passed=True, updates=16,
                source='existing pureTheiaC0 training' if args.arm == 'zero' else 'independent positive16 qualification'))
        if index >= target:
            restores.append(dict(fields={k: row[k] for k in fields + ['delta_loss', 'zero_change_loss']},
                optimizer=cpu_copy(opt.state_dict()), rng=cpu_copy(rng())))
            if len(restores) == 2:
                assert same_values(restores[0], restores[1])
                write(out / 'all_state_restore.json', dict(passed=True, optimizer_RNG_losses_exact=True, parameters_exact_in_core=True))
                restores.clear()
        return row

    def measured_validate(runtime, data, requested):
        indices = list(range(142)) if full and data.split == 'validation' else requested
        return validate(runtime, data, indices)

    def corrected_write(path, value):
        if path.name == 'protocol.json':
            value.update(v44_plan_sha256=identity['identity_sha256'], head_lr=1e-5, video_or_method_lr=1e-5,
                arm=args.arm, delta_weight=0. if args.arm == 'zero' else calibration['coefficient'],
                current_future_video_tokens_and_native_action_protocol_unchanged=True,
                new_teacher=False, augmentation=None, batch_size=1, accumulation=1,
                extra_target='real future minus current Theia patch features, same two-view grid',
                loss_only_teacher=True, scope='cleanLIBERO10 training; existing episode-level split')
        original_write(path, value)

    core.Runtime, core.save, core.load = factory, save, load
    core.update, core.validate, core.write = checked_update, measured_validate, corrected_write
    core.run(Namespace(label=out.parents[1].name, seed=0, updates=target,
        resume=str(resume) if resume is not None else None, small_fit=small, weight=.1), MODE)
    assert json.loads((out / 'all_state_restore.json').read_text())['passed']
    physical = (out / 'latest.pt').resolve(); locked = physical.with_name(f'step_{target:05d}_locked.pt')
    assert not locked.exists(); os.link(physical, locked); link_checkpoint(out / locked.name, locked)
    write(out / 'locked_endpoint.json', dict(status='completed', path=str(locked), step=target, sha256=sha(locked),
        checkpoint_bytes=locked.stat().st_size, source_plan_sha256=identity['identity_sha256']))


if __name__ == '__main__':
    main()
