"""Independent C0 pilot; no continuation of any v34/v35 trained weights."""
from argparse import ArgumentParser, Namespace
import json
import os
from pathlib import Path
import shutil
import torch

from v6 import train as core
from v6.data import Windows
from v6.storage import checkpoint_destination, link_checkpoint
from v7.train import optimizer
from v33.common import ROOT, allocation, digest, now, sha, write
from v34 import safe_storage
from .runtime import Runtime, SOURCES
from .train import update
from .qualify_training import cpu_copy
from v6.checkpoint import rng
from v34.verify_training import same_values

BASE = ROOT / 'alignment/v36'


def main():
    parser = ArgumentParser()
    parser.add_argument('--source', choices=SOURCES, required=True)
    args = parser.parse_args()
    allocation()
    plan = json.loads((BASE / 'training_plan.json').read_text())
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    for path, expected in plan['sources'].items():
        assert sha(ROOT / path) == expected, path
    qualification = json.loads((BASE / 'training_qualification.json').read_text())
    assert qualification['status'] == 'completed'
    assert qualification['plan_sha256'] == plan['qualification_plan_sha256']
    assert qualification['native_bypass_exact_common_parameters_optimizer_rng']
    assert qualification['all_four_restore_and_native_inference_passed']
    assert qualification['both_readouts_receive_action_gradient_and_update']
    assert qualification['both_small_fit_action_losses_improved']
    safe_storage.BASE = BASE
    safe_storage.storage_check(1_000_000_000)
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    validation = Windows('validation')
    indices = list(range(2 * len(validation.episodes)))
    assert len(indices) == 142
    out = BASE / 'outputs' / f'{args.source}_pilot5000_attempt0/warm_theia/seed0'
    assert not out.exists()
    original_save, original_validate, original_write = core.save, core.validate, core.write
    core.BASE, core.optimizer_for = BASE, optimizer

    def factory(destination, mode, seed):
        assert mode == 'warm_theia' and seed == 0
        runtime = Runtime(destination, args.source, seed)
        assert runtime.initialization['C0'] == plan['C0']
        runtime.initialization.update(v36_pilot_plan_sha256=plan['identity_sha256'],
                                      v36_prelocked_endpoint=5000)
        write(Path(destination) / 'initialization.json', runtime.initialization)
        write(Path(destination) / 'v36_plan.json', plan)
        for path in plan['sources']:
            target = Path(destination) / 'source_snapshot_complete' / path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / path, target)
        target = checkpoint_destination(Path(destination) / 'smoke_actions.npy')
        (Path(destination) / 'smoke_actions.npy').symlink_to(target)
        return runtime

    def validate(runtime, data, requested):
        assert data.split == 'validation'
        return original_validate(runtime, data, indices)

    def save(path, runtime, opt, step, coverage):
        safe_storage.storage_check(200_000_000)
        size = original_save(path, runtime, opt, step, coverage)
        if step % 1000 == 0 or step == 5000:
            physical = Path(path).resolve()
            locked = physical.with_name(f'step_{step:05d}_locked.pt')
            if not locked.exists():
                os.link(physical, locked)
            link_checkpoint(Path(path).with_name(locked.name), locked)
        return size

    reference = [json.loads(line) for line in (BASE / 'outputs' /
        f'{args.source}_smoke16_attempt0/warm_theia/seed0/updates.jsonl').read_text().splitlines()]
    fields = ['sample', 'action_loss', 'alignment_loss', 'video_loss', 'grad_norm', 'readout_gradient_norm']
    restores = []

    def checked_update(runtime, data, item, index, opt, weight=.1, diagnostic=False):
        row = update(runtime, data, item, index, opt, weight, diagnostic)
        if index < 16:
            assert {k: row[k] for k in fields} == {k: reference[index][k] for k in fields}
            if index == 15:
                write(out / 'initial_prefix_exact.json', dict(passed=True, updates=16,
                    independent_C0=True, reference='same-source independent qualification run'))
        if index >= 5000:
            restores.append(dict(fields={k: row[k] for k in fields},
                                 optimizer=cpu_copy(opt.state_dict()), rng=cpu_copy(rng())))
            if len(restores) == 2:
                assert same_values(restores[0], restores[1])
                write(out / 'all_state_restore.json', dict(passed=True,
                    optimizer_exact=True, RNG_exact=True, fields=restores[-1]['fields']))
        if (index + 1) % 1000 == 0 and index + 1 != 5000:
            measured = validate(runtime, validation, indices)
            write(out / f'validation_{index + 1:05d}.json', measured)
            with (out / 'validation_curve.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(step=index + 1, **{k: v for k, v in measured.items() if k != 'samples'})) + '\n')
        return row

    def correct_write(path, value):
        if path.name == 'protocol.json':
            value.update(validation_indices=indices, validation_specs=[validation.spec(i) for i in indices],
                head_lr=1e-5, video_or_method_lr=1e-5,
                selection='prelocked5000 endpoint; 71 held-out episodes /142 fixed windows',
                source=plan['identity_sha256'], current_semantic_source=args.source)
        original_write(path, value)

    core.Runtime, core.update, core.validate, core.save, core.write = factory, checked_update, validate, save, correct_write
    core.run(Namespace(label=f'{args.source}_pilot5000_attempt0', seed=0, updates=5000,
                       resume=None, small_fit=False, weight=.1), 'warm_theia')


if __name__ == '__main__':
    main()
