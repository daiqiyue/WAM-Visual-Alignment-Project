"""Full clean-data DINOv3 patch teacher, independently from C0 after qualification review."""
from argparse import ArgumentParser, Namespace
from pathlib import Path
import json
import os
import shutil
import torch
from v33.common import ROOT, allocation, digest, now, sha, write
from v34 import safe_storage
from v34.verify_training import same_values
from v36.qualify_training import cpu_copy
from v6 import train as core
from v6.checkpoint import rng
from v6.data import Windows
from v6.storage import checkpoint_destination, link_checkpoint
from v7.train import optimizer
from .common import BASE, Runtime
from v50.train import update
from .common import validate


def execution_plan():
    value = json.loads((BASE / 'main_execution_plan.json').read_text())
    assert value['identity_sha256'] == digest({k: v for k, v in value.items() if k != 'identity_sha256'})
    for name, expected in value['sources'].items():
        assert sha(ROOT / name) == expected, name
    return value


def location(target):
    return BASE / 'outputs' / f'dinov3_full{target}_attempt0/warm_theia/seed0'


def main():
    parser = ArgumentParser(); parser.add_argument('--target', required=True, type=int, choices=[5000, 10000, 15000, 20000])
    args = parser.parse_args(); allocation(); identity = execution_plan()
    admission = json.loads((BASE / 'main_admission.json').read_text())
    assert admission['status'] == 'admitted_independent_C0_main' and admission['execution_plan_sha256'] == identity['identity_sha256']
    assert admission['identity_sha256'] == digest({k: v for k, v in admission.items() if k != 'identity_sha256'})
    assert sha(ROOT / 'alignment/v50/review512_v1/results/summary.json') == admission['qualification_review_sha256']
    assert sha(BASE / 'deployment_verified.json') == admission['deployment_proof_sha256']
    assert json.loads((BASE / 'deployment_verified.json').read_text())['status'] == 'completed'
    target = args.target; start = target - 5000; out = location(target); assert not out.exists()
    resume = None
    if start:
        proof = json.loads((BASE / f'main_endpoint_{start}_verified.json').read_text())
        assert proof['status'] == 'completed' and proof['target'] == start
        resume = Path(proof['checkpoint']); assert sha(resume) == proof['checkpoint_sha256']
    safe_storage.BASE = BASE; safe_storage.storage_check(3_000_000_000)
    torch.set_num_threads(8); torch.use_deterministic_algorithms(True); torch.backends.cudnn.benchmark = False
    original_save, original_load, original_write = core.save, core.load, core.write
    core.BASE = BASE; core.optimizer_for = optimizer
    validation = Windows('validation'); indices = list(range(142)); assert len(validation.episodes) == 71
    reference = [json.loads(x) for x in (ROOT / 'alignment/v50/outputs/dinov3_smoke16_attempt0/warm_theia/seed0/updates.jsonl').read_text().splitlines()]
    assert len(reference) == 16
    restored_updates = []; saved_steps = {}

    def factory(destination, mode, seed):
        assert Path(destination) == out and mode == 'warm_theia' and seed == 0
        runtime = Runtime(destination, mode, seed, arm='dinov3')
        runtime.initialization.update(v51_main_execution_plan_sha256=identity['identity_sha256'])
        write(out / 'initialization.json', runtime.initialization)
        for name in identity['sources']:
            copied = out / 'source_snapshot_main' / name
            copied.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(ROOT / name, copied)
        write(out / 'main_execution_plan.json', identity)
        physical = checkpoint_destination(out / 'smoke_actions.npy'); (out / 'smoke_actions.npy').symlink_to(physical)
        predict = runtime.predict_action

        def label_free(current, seed):
            labels, teacher_forward = runtime.teacher.targets, runtime.teacher.model.forward
            def forbidden(*_args, **_kwargs):
                raise AssertionError('Loss-only GT future or teacher called during actor execution')
            runtime.teacher.targets = forbidden; runtime.teacher.model.forward = forbidden
            try: result = predict(current, seed)
            finally: runtime.teacher.targets = labels; runtime.teacher.model.forward = teacher_forward
            write(out / 'label_free_inference.json', dict(passed=True, teacher_not_called=True))
            return result
        runtime.predict_action = label_free
        return runtime

    def measured_validate(runtime, data, requested):
        return validate(runtime, data, indices if data.split == 'validation' else requested)

    def checked_update(runtime, data, item, index, opt, weight=.1, diagnostic=False):
        row = update(runtime, data, item, index, opt, weight, diagnostic)
        if not start and index < 16:
            fields = ['sample', 'action_loss', 'alignment_loss', 'video_loss', 'grad_norm']
            assert {k: row[k] for k in fields} == {k: reference[index][k] for k in fields}, index
            if index == 15: write(out / 'positive16_prefix_exact.json', dict(passed=True, updates=16))
        if index >= target:
            restored_updates.append(dict(row={k: row[k] for k in ['sample', 'action_loss', 'alignment_loss', 'video_loss', 'grad_norm']},
                optimizer=cpu_copy(opt.state_dict()), rng=cpu_copy(rng())))
            if len(restored_updates) == 2:
                assert same_values(restored_updates[0], restored_updates[1])
                write(out / 'all_state_restore.json', dict(passed=True, parameters_exact_in_core=True, optimizer_RNG_nextupdate_exact=True))
        elif (index + 1) % 1000 == 0 and index + 1 not in [target // 2, target]:
            metrics = measured_validate(runtime, validation, indices)
            write(out / f'validation_{index + 1:05d}.json', metrics)
            with (out / 'validation_curve.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(step=index + 1, **{k: v for k, v in metrics.items() if k != 'samples'})) + '\n')
            runtime.reference_cache.clear()
        return row

    def save(path, runtime, opt, step, coverage):
        if step != target and step % 1000: return 0
        if step in saved_steps:
            assert same_values(rng(), saved_steps[step]['rng'])
            return saved_steps[step]['bytes']
        safe_storage.storage_check(300_000_000)
        write(out / 'teacher_training_cost.json', runtime.teacher.cost())
        size = original_save(path, runtime, opt, step, coverage)
        saved_steps[step] = dict(bytes=size, rng=cpu_copy(rng()))
        return size

    def load(path, runtime, opt=None):
        assert opt is not None
        state = original_load(path, runtime, opt)
        if Path(path).absolute() == (out / 'latest.pt').absolute():
            assert state['step'] == target
        else:
            assert resume is not None and Path(path).absolute() == resume.absolute() and state['step'] == start
            write(out / 'resume_origin.json', dict(step=start, checkpoint=str(path), checkpoint_sha256=sha(path), parameters_optimizer_RNG_restored=True))
            # Validation restores RNG, so it cannot change the continuation's sampling sequence.
            measured = measured_validate(runtime, validation, indices)
            write(out / f'validation_{start:05d}.json', measured)
        return state

    def protocol_write(path, value):
        if path.name == 'protocol.json':
            value.update(validation_indices=indices, validation_specs=[validation.spec(i) for i in indices],
                selection='all71 held-out episodes, fixed25/75percent windows; prelocked20k endpoint',
                v51_main_execution_plan_sha256=identity['identity_sha256'], start=start, target=target,
                head_lr=1e-5, video_or_method_lr=1e-5, batch_size=1, accumulation=1,
                training='cleanLIBERO10only', independent_C0_first_segment=True, no_qualification_parameter_inheritance=True,
                only_method_change='ordinaryTheia to frozen denseDINOv3 patch teacher and appropriate preprocessing; raw RGB unchanged', augmentation=None)
        original_write(path, value)

    core.Runtime, core.update, core.validate = factory, checked_update, measured_validate
    core.save, core.load, core.write = save, load, protocol_write
    core.run(Namespace(label=out.parents[1].name, seed=0, updates=target, resume=str(resume) if resume is not None else None,
        small_fit=False, weight=.1), 'warm_theia')
    assert json.loads((out / 'all_state_restore.json').read_text())['passed']
    physical = (out / 'latest.pt').resolve(); locked = physical.with_name(f'step_{target:05d}_locked.pt')
    assert not locked.exists(); os.link(physical, locked); link_checkpoint(out / locked.name, locked)
    write(out / 'locked_endpoint.json', dict(status='completed', step=target, checkpoint=str(locked), sha256=sha(locked),
        execution_plan_sha256=identity['identity_sha256']))


if __name__ == '__main__':
    main()
