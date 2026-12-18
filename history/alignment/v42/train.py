"""Extend own20k to a fixed50k budget only after an actual clean-curve review."""
from argparse import ArgumentParser, Namespace
import json
import os
from pathlib import Path
import shutil

import torch
from v6 import train as core
from v6.checkpoint import rng
from v6.data import Windows
from v6.runtime import Runtime
from v6.storage import checkpoint_destination, link_checkpoint
from v33.common import ROOT, SHARED, allocation, digest, sha, write
from v34 import safe_storage
from v34.verify_training import same_values
from v36.qualify_training import cpu_copy

BASE = ROOT / 'alignment/v42'
ARMS = ('scratch_baseline', 'full_head_theia')
MODES = dict(scratch_baseline='multilayer_baseline', full_head_theia='agra_theia')


def plan():
    value = json.loads((BASE / 'training_plan.json').read_text())
    assert value['identity_sha256'] == digest({k: v for k, v in value.items() if k != 'identity_sha256'})
    for name, expected in value['sources'].items():
        assert sha(ROOT / name) == expected, name
    return value


def location(arm, target):
    return BASE / 'outputs' / f'through{target}_attempt0' / arm / 'seed0'


def main():
    parser = ArgumentParser()
    parser.add_argument('--arm', required=True, choices=ARMS)
    parser.add_argument('--target', required=True, type=int, choices=[20016, 30000, 40000, 50000])
    args = parser.parse_args()
    allocation()
    identity = plan()
    admission = json.loads((BASE / f'{args.arm}_admission.json').read_text())
    assert admission['identity_sha256'] == digest({k: v for k, v in admission.items() if k != 'identity_sha256'})
    assert admission['training_plan_sha256'] == identity['identity_sha256']
    assert admission['agent_review_completed'] and admission['extend_unchanged_to50000']
    assert sha(admission['source_endpoint_proof']) == admission['source_endpoint_proof_sha256']
    qualification = args.target == 20016
    start = 20000 if qualification else args.target - 10000
    if start == 20000:
        resume = Path(admission['checkpoint'])
        expected = admission['checkpoint_sha256']
        source_folder = Path(admission['source_folder'])
    else:
        proof = json.loads((BASE / f'{args.arm}_{start}_verified.json').read_text())
        assert proof['status'] == 'completed' and proof['target'] == start
        resume, expected = Path(proof['checkpoint']), proof['checkpoint_sha256']
        source_folder = location(args.arm, start)
    if not qualification:
        gate = json.loads((BASE / f'{args.arm}_20016_verified.json').read_text())
        assert gate['status'] == 'completed'
    assert resume.resolve().is_relative_to(SHARED) and sha(resume) == expected
    out = location(args.arm, args.target)
    assert not out.exists(), 'Keep old/failed outputs; use a separate recovery attempt'
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    safe_storage.BASE = BASE
    safe_storage.storage_check(6_000_000_000 if qualification else 12_000_000_000)
    original_load, original_save = core.load, core.save
    original_update, original_validate, original_write = core.update, core.validate, core.write
    core.BASE = BASE
    validation = Windows('validation'); indices = list(range(2 * len(validation.episodes)))
    assert len(indices) == 142
    loaded, measured, saved, restores = False, set(), {}, []
    fields = ['sample', 'action_loss', 'alignment_loss', 'video_loss', 'grad_norm']
    reference = None
    if not qualification and start == 20000:
        reference = [json.loads(line) for line in (location(args.arm, 20016) / 'updates.jsonl').read_text().splitlines()]
        assert len(reference) == 16

    def measure(runtime, step):
        if step in measured:
            return
        value = original_validate(runtime, validation, indices)
        write(out / f'validation_{step:05d}.json', value)
        with (out / 'validation_curve.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(step=step, **{k: v for k, v in value.items() if k != 'samples'})) + '\n')
        runtime.reference_cache.clear(); measured.add(step)

    def factory(destination, mode, seed):
        assert mode == MODES[args.arm] and seed == 0
        runtime = Runtime(destination, mode, seed)
        assert runtime.initial_head_sha256 == identity['initial_action_and_bridge_sha256']
        assert runtime.initialization['action_parameters'] == 167287560
        assert (runtime.teacher is not None) == (args.arm == 'full_head_theia')
        if runtime.teacher is not None:
            assert runtime.teacher.kind == 'theia'
            assert runtime.teacher.identity['revision'] == identity['teacher_revision']
            assert not any(p.requires_grad for p in runtime.teacher.model.parameters())
        # Keep the old initialization object byte-for-byte compatible; provenance is separate.
        write(Path(destination) / 'long_training_plan.json', identity)
        for name in identity['sources']:
            target = Path(destination) / 'source_snapshot_complete' / name
            target.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(ROOT / name, target)
        target = checkpoint_destination(Path(destination) / 'smoke_actions.npy')
        (Path(destination) / 'smoke_actions.npy').symlink_to(target)
        native_predict = runtime.predict_action

        def without_label_teacher(current, action_seed):
            original_targets = runtime.teacher.targets if runtime.teacher is not None else None
            def forbidden(*_args, **_kwargs):
                raise AssertionError('A supervision teacher was called during native action sampling')
            if original_targets is not None:
                runtime.teacher.targets = forbidden
            try:
                value = native_predict(current, action_seed)
            finally:
                if original_targets is not None:
                    runtime.teacher.targets = original_targets
            write(out / 'inference_no_label_teacher.json', dict(passed=True, native_sampler_ran=True,
                label_targets_never_called=True, action_memory_path_unchanged=True))
            return value
        runtime.predict_action = without_label_teacher
        return runtime

    def load(path, runtime, optimizer=None):
        nonlocal loaded
        state = original_load(path, runtime, optimizer)
        if not loaded:
            assert state['step'] == start and optimizer is not None
            assert [g['lr'] for g in optimizer.param_groups] == [1e-4, 1e-5]
            loaded = True; measure(runtime, start)
            assert json.loads((out / f'validation_{start:05d}.json').read_text()) == json.loads(
                (source_folder / f'validation_{start:05d}.json').read_text())
            write(out / 'resume_origin.json', dict(step=start, checkpoint=str(path), sha256=sha(path),
                optimizer_RNG_restored=True, source_validation_exact=True, initialization_unchanged=True,
                admission_sha256=sha(BASE / f'{args.arm}_admission.json'), training_plan_sha256=identity['identity_sha256']))
        return state

    def save(path, runtime, optimizer, step, coverage):
        if step != args.target and step % 2500:
            return 0
        if step in saved:
            assert same_values(rng(), saved[step]['rng'])
            return saved[step]['size']
        safe_storage.storage_check(3_000_000_000)
        size = original_save(path, runtime, optimizer, step, coverage)
        saved[step] = dict(size=size, rng=cpu_copy(rng()))
        return size

    def update(runtime, data, item, index, optimizer, weight=.1, diagnostic=False):
        if index % 2500 == 0:
            safe_storage.storage_check(5_000_000_000)
        row = original_update(runtime, data, item, index, optimizer, weight, diagnostic)
        if reference is not None and index < 20016:
            assert {k: row[k] for k in fields} == {k: reference[index - 20000][k] for k in fields}
            if index == 20015:
                write(out / 'qualification_prefix_exact.json', dict(passed=True, updates=16,
                    origin='own original20k; no qualification-update warmstart'))
        if index >= args.target:
            restores.append(dict(fields={k: row[k] for k in fields},
                optimizer=cpu_copy(optimizer.state_dict()), rng=cpu_copy(rng())))
            if len(restores) == 2:
                assert same_values(restores[0], restores[1])
                write(out / 'all_state_restore.json', dict(passed=True, optimizer_exact=True,
                    RNG_exact=True, losses_exact=True, all_trainable_tensors_exact_in_core=True))
                restores.clear()
        elif (index + 1) % 2500 == 0 and index + 1 != args.target:
            measure(runtime, index + 1)
        return row

    def validate(runtime, data, requested):
        return original_validate(runtime, data, indices)

    def corrected_write(path, value):
        if path.name == 'protocol.json':
            value.update(validation_indices=indices, validation_specs=[validation.spec(i) for i in indices],
                training_plan_sha256=identity['identity_sha256'], no_architecture_teacher_LR_loss_change=True,
                initial_resume_step=start, batch_size=1, accumulation=1, checkpoint_interval=2500,
                selection='fixed50k after clean20k sufficiency review; no Plus-success checkpoint selection')
        original_write(path, value)

    core.Runtime, core.load, core.save = factory, load, save
    core.update, core.validate, core.write = update, validate, corrected_write
    core.run(Namespace(label=out.parents[1].name, seed=0, updates=args.target,
        resume=str(resume), small_fit=False, weight=.1 if args.arm == 'full_head_theia' else 0.), MODES[args.arm])
    assert json.loads((out / 'all_state_restore.json').read_text())['passed']
    physical = (out / 'latest.pt').resolve(); locked = physical.with_name(f'step_{args.target:05d}_locked.pt')
    assert not locked.exists(); os.link(physical, locked); link_checkpoint(out / locked.name, locked)
    write(out / 'locked_endpoint.json', dict(status='completed', step=args.target, sha256=sha(locked),
        path=str(locked), same_inode_as_latest=True, training_plan_sha256=identity['identity_sha256']))


if __name__ == '__main__':
    main()
