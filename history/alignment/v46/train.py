"""Matched action-visibleP duration extension; all v39 source and20k results stay frozen."""
from argparse import ArgumentParser, Namespace
import json
import os
from pathlib import Path
import shutil

import torch
from v6 import train as core
from v6.checkpoint import rng
from v6.data import Windows
from v6.storage import checkpoint_destination, link_checkpoint
from v33.common import ROOT, allocation, digest, sha, write
from v34 import safe_storage
from v34.verify_training import same_values
from v36.qualify_training import cpu_copy
from v39.runtime import Runtime, ARMS
BASE = ROOT / 'alignment/v46'
from v39.train import plan as original_plan
from v39.continue_train import location as source_location


def continuation_plan():
    value = json.loads((BASE / 'continuation_training_plan.json').read_text())
    assert value['identity_sha256'] == digest({k: v for k, v in value.items() if k != 'identity_sha256'})
    for name, expected in value['sources'].items():
        assert sha(ROOT / name) == expected, name
    decision = json.loads((BASE / 'decision_after20000.json').read_text())
    assert decision['continue_both_unchanged_to50000'] is True
    return value


def location(arm, target):
    return BASE / 'outputs' / f'continuation{target}_attempt0' / arm / 'seed0'


def checkpoint(arm, step):
    folder = source_location(arm, step) if step == 20000 else location(arm, step)
    return folder / f'step_{step:05d}_locked.pt'


def main():
    parser = ArgumentParser()
    parser.add_argument('--arm', required=True, choices=ARMS)
    parser.add_argument('--target', required=True, type=int, choices=[20016, 30000, 40000, 50000])
    args = parser.parse_args()
    allocation()
    identity, continuation = original_plan(), continuation_plan()
    qualification = args.target == 20016
    start = 20000 if qualification else args.target - 10000
    if qualification or start == 20000:
        proof = json.loads((ROOT / 'alignment/v39' / f'{args.arm}_20000_continuation_verified.json').read_text())
        assert proof['status'] == 'completed' and proof['target'] == 20000
    else:
        proof = json.loads((BASE / f'{args.arm}_{start}_continuation_verified.json').read_text())
        assert proof['status'] == 'completed' and proof['target'] == start
    if not qualification:
        gate = json.loads((BASE / f'{args.arm}_20016_continuation_verified.json').read_text())
        assert gate['status'] == 'completed'
    resume = checkpoint(args.arm, start)
    assert sha(resume) == proof['checkpoint_sha256']
    out = location(args.arm, args.target)
    assert not out.exists(), 'Preserve failed attempts; use a separate explicit recovery driver'
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    safe_storage.BASE = BASE
    safe_storage.storage_check(6_000_000_000 if qualification else 12_000_000_000)
    original_load, original_save = core.load, core.save
    original_update, original_validate, original_write = core.update, core.validate, core.write
    validation = Windows('validation')
    indices = list(range(2 * len(validation.episodes)))
    assert len(indices) == 142
    core.BASE = BASE
    loaded, measured, saved_steps, restores = False, set(), {}, []
    fields = ['sample', 'action_loss', 'alignment_loss', 'video_loss', 'grad_norm']
    reference = None
    if not qualification and start == 20000:
        reference = [json.loads(x) for x in (location(args.arm, 20016) / 'updates.jsonl').read_text().splitlines()]
        assert len(reference) == 16

    def measure(runtime, step):
        if step in measured:
            return
        value = original_validate(runtime, validation, indices)
        write(out / f'validation_{step:05d}.json', value)
        with (out / 'validation_curve.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(step=step, **{k: v for k, v in value.items() if k != 'samples'})) + '\n')
        runtime.reference_cache.clear()
        measured.add(step)

    def factory(destination, mode, seed):
        assert mode == args.arm and seed == 0
        runtime = Runtime(destination, mode, seed)
        runtime.out_for_checks = Path(destination)
        runtime.initialization['v39_plan_sha256'] = identity['identity_sha256']
        write(Path(destination) / 'initialization.json', runtime.initialization)
        write(Path(destination) / 'continuation_plan.json', continuation)
        assert (runtime.teacher is not None) == (args.arm == 'semantic_theia')
        if runtime.teacher is not None:
            assert not any(p.requires_grad for p in runtime.teacher.model.parameters())
        for name in continuation['sources']:
            target = Path(destination) / 'source_snapshot_complete' / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, target)
        physical = checkpoint_destination(Path(destination) / 'smoke_actions.npy')
        (Path(destination) / 'smoke_actions.npy').symlink_to(physical)
        return runtime

    def load(path, runtime, optimizer=None):
        nonlocal loaded
        state = original_load(path, runtime, optimizer)
        if not loaded:
            assert state['step'] == start and optimizer is not None
            assert [g['lr'] for g in optimizer.param_groups] == [1e-4, 1e-5]
            loaded = True
            measure(runtime, start)
            before = json.loads((Path(proof['checkpoint']).parent / f'validation_{start:05d}.json').read_text())
            after = json.loads((out / f'validation_{start:05d}.json').read_text())
            assert before == after, 'Resumed full validation must reproduce the source endpoint'
            write(out / 'resume_origin.json', dict(step=start, checkpoint=str(path), sha256=sha(path),
                optimizer_and_RNG_restored=True, original_validation_exact=True,
                original_plan_sha256=identity['identity_sha256'], continuation_plan_sha256=continuation['identity_sha256']))
        return state

    def save(path, runtime, optimizer, step, coverage):
        if step != args.target and step % 2500:
            return 0
        if step in saved_steps:
            assert same_values(rng(), saved_steps[step]['rng'])
            return saved_steps[step]['size']
        safe_storage.storage_check(3_000_000_000)
        size = original_save(path, runtime, optimizer, step, coverage)
        saved_steps[step] = dict(size=size, rng=cpu_copy(rng()))
        return size

    def update(runtime, data, item, index, optimizer, weight=.1, diagnostic=False):
        if index % 2500 == 0:
            safe_storage.storage_check(5_000_000_000)
        row = original_update(runtime, data, item, index, optimizer, weight, diagnostic)
        if reference is not None and index < 20016:
            assert {k: row[k] for k in fields} == {k: reference[index - 20000][k] for k in fields}
            if index == 20015:
                write(out / 'qualification_prefix_exact.json', dict(passed=True, updates=16,
                    origin='own original20000, not20016 qualification'))
        if index >= args.target:
            restores.append(dict(fields={k: row[k] for k in fields},
                optimizer=cpu_copy(optimizer.state_dict()), rng=cpu_copy(rng())))
            if len(restores) == 2:
                assert same_values(restores[0], restores[1])
                write(out / 'all_state_restore.json', dict(passed=True, optimizer_exact=True,
                    RNG_exact=True, losses_exact=True, parameters_exact_checked_by_core=True))
                restores.clear()
        elif (index + 1) % 2500 == 0 and index + 1 != args.target:
            measure(runtime, index + 1)
        return row

    def validate(runtime, data, requested):
        return original_validate(runtime, data, indices)

    def corrected_write(path, value):
        if path.name == 'protocol.json':
            value.update(validation_indices=indices, validation_specs=[validation.spec(i) for i in indices],
                selection='fixed clean held-out validation; unchanged50k budget; no Plus selection',
                original_plan_sha256=identity['identity_sha256'], continuation_plan_sha256=continuation['identity_sha256'],
                action_visible_projector=True, batch_size=1, accumulation=1, initial_resume_step=start,
                teacher='frozen Theia CDiV loss only' if args.arm == 'semantic_theia' else 'none')
        original_write(path, value)

    core.Runtime, core.load, core.save = factory, load, save
    core.update, core.validate, core.write = update, validate, corrected_write
    core.run(Namespace(label=out.parents[1].name, seed=0, updates=args.target,
        resume=str(resume), small_fit=False, weight=.1 if args.arm == 'semantic_theia' else 0.), args.arm)
    assert json.loads((out / 'all_state_restore.json').read_text())['passed']
    physical = (out / 'latest.pt').resolve()
    locked = physical.with_name(f'step_{args.target:05d}_locked.pt')
    assert not locked.exists()
    os.link(physical, locked)
    link_checkpoint(out / locked.name, locked)
    write(out / 'locked_endpoint.json', dict(status='completed', step=args.target, sha256=sha(locked),
        path=str(locked), same_inode_as_latest=True, continuation_plan_sha256=continuation['identity_sha256']))


if __name__ == '__main__':
    main()
