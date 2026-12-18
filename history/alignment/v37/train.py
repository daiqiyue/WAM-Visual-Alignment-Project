"""Resume the original scratch-head baseline without changing its objectives."""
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
from v33.common import ROOT, allocation, digest, sha, write
from v34 import safe_storage
from v34.verify_training import same_values
from v36.qualify_training import cpu_copy

BASE = ROOT / 'alignment/v37'


def read_plan():
    plan = json.loads((BASE / 'training_plan.json').read_text())
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    for path, expected in plan['sources'].items():
        assert sha(ROOT / path) == expected, path
    return plan


def location(target, qualification=False):
    label = 'qualification5016_attempt0' if qualification else f'baseline{target}_attempt0'
    return BASE / 'outputs' / label / 'multilayer_baseline/seed0'


def main():
    parser = ArgumentParser()
    parser.add_argument('--qualification', action='store_true')
    parser.add_argument('--target', type=int, choices=[10000, 15000, 20000], default=10000)
    args = parser.parse_args()
    allocation()
    plan = read_plan()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    safe_storage.BASE = BASE
    safe_storage.storage_check(12_000_000_000)
    if args.qualification:
        start, stop = 5000, 5016
        resume = Path(plan['resume_checkpoint'])
    else:
        qualification = json.loads((location(5016, True) / 'status.json').read_text())
        assert qualification['status'] == 'completed'
        assert qualification['updates_completed'] == 5016
        assert qualification['resume_test']['passed'] and qualification['inference_test']['exact_repeat']
        assert json.loads((location(5016, True) / 'all_state_restore.json').read_text())['passed']
        start, stop = args.target - 5000, args.target
        resume = Path(plan['resume_checkpoint']) if start == 5000 else location(start) / f'step_{start:05d}_locked.pt'
        if start != 5000:
            previous = json.loads((location(start) / 'status.json').read_text())
            assert previous['status'] == 'completed' and previous['updates_completed'] == start
            assert json.loads((location(start) / 'all_state_restore.json').read_text())['passed']
    assert resume.is_file()
    if start == 5000:
        assert sha(resume) == plan['resume_checkpoint_sha256']
    output = location(stop, args.qualification)
    assert not output.exists(), 'Use a new attempt rather than overwrite old evidence'
    validation = Windows('validation')
    validation_indices = list(range(2 * len(validation.episodes)))
    assert len(validation.episodes) == 71 and len(validation_indices) == 142
    original_load, original_save = core.load, core.save
    original_update, original_validate, original_write = core.update, core.validate, core.write
    core.BASE = BASE
    initial_loaded = False
    restore_states = []
    measured = set()

    def measure(runtime, step):
        if step in measured:
            return
        result = original_validate(runtime, validation, validation_indices)
        write(output / f'validation_{step:05d}.json', result)
        with (output / 'validation_curve.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(step=step, **{k: v for k, v in result.items() if k != 'samples'})) + '\n')
        runtime.reference_cache.clear()
        measured.add(step)

    def factory(destination, mode, seed):
        assert mode == 'multilayer_baseline' and seed == 0
        runtime = Runtime(destination, mode, seed)
        assert runtime.teacher is None
        assert runtime.initialization['action_parameters'] == 167287560
        # Keep initialization byte-for-byte compatible with the old checkpoint.
        write(Path(destination) / 'v37_plan.json', plan)
        for path in plan['sources']:
            target = Path(destination) / 'source_snapshot_complete' / path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / path, target)
        physical = checkpoint_destination(Path(destination) / 'smoke_actions.npy')
        (Path(destination) / 'smoke_actions.npy').symlink_to(physical)
        return runtime

    def load(path, runtime, optimizer=None):
        nonlocal initial_loaded
        state = original_load(path, runtime, optimizer)
        if not initial_loaded:
            assert state['step'] == start
            assert optimizer is not None
            assert [group['lr'] for group in optimizer.param_groups] == [1e-4, 1e-5]
            initial_loaded = True
            measure(runtime, start)
            write(output / 'resume_origin.json', dict(checkpoint=str(path), sha256=sha(path),
                step=start, optimizer_and_RNG_restored=True, initialization_unchanged=True,
                clean_train_only=True, v37_plan_sha256=plan['identity_sha256']))
        return state

    def save(path, runtime, optimizer, step, coverage):
        if step % 1000 and step != stop:
            return 0  # Only checkpoint frequency changes; no optimizer/RNG change.
        safe_storage.storage_check(3_000_000_000)
        size = original_save(path, runtime, optimizer, step, coverage)
        if step == stop:
            physical = Path(path).resolve()
            locked = physical.with_name(f'step_{step:05d}_locked.pt')
            if not locked.exists():
                os.link(physical, locked)
            link_checkpoint(Path(path).with_name(locked.name), locked)
        return size

    fields = ['sample', 'action_loss', 'alignment_loss', 'video_loss', 'grad_norm']
    reference = None
    if not args.qualification and start == 5000:
        reference = [json.loads(line) for line in (location(5016, True) / 'updates.jsonl').read_text().splitlines()]
        assert len(reference) == 16

    def update(runtime, data, item, index, optimizer, weight=.1, diagnostic=False):
        row = original_update(runtime, data, item, index, optimizer, weight, diagnostic)
        if reference is not None and index < 5016:
            assert {k: row[k] for k in fields} == {k: reference[index - 5000][k] for k in fields}
            if index == 5015:
                write(output / 'qualification_prefix_exact.json', dict(passed=True, updates=16,
                    origin='original5000, not qualification5016'))
        if index >= stop:
            restore_states.append(dict(fields={k: row[k] for k in fields},
                optimizer=cpu_copy(optimizer.state_dict()), rng=cpu_copy(rng())))
            if len(restore_states) == 2:
                assert same_values(restore_states[0], restore_states[1])
                write(output / 'all_state_restore.json', dict(passed=True,
                    optimizer_exact=True, RNG_exact=True, all_losses_exact=True))
                restore_states.clear()
        elif (index + 1) % 1000 == 0 and index + 1 != stop:
            measure(runtime, index + 1)
        return row

    def validate(runtime, data, requested):
        return original_validate(runtime, data, validation_indices)

    def corrected_write(path, value):
        if path.name == 'protocol.json':
            value.update(validation_indices=validation_indices,
                validation_specs=[validation.spec(i) for i in validation_indices],
                selection='prelocked training-adequacy endpoints;71 held-out episodes/142 windows',
                v37_plan_sha256=plan['identity_sha256'], head_lr=1e-4, video_or_method_lr=1e-5,
                no_alignment_teacher=True, initial_resume_step=start,
                checkpoint_frequency=1000, teacher_or_architecture_change=False)
        original_write(path, value)

    core.Runtime, core.load, core.save = factory, load, save
    core.update, core.validate, core.write = update, validate, corrected_write
    core.run(Namespace(label=output.parents[1].name, seed=0, updates=stop,
        resume=str(resume), small_fit=False, weight=.1), 'multilayer_baseline')
    assert (output / 'all_state_restore.json').is_file()


if __name__ == '__main__':
    main()
