"""Fixed 20k clean-only candidate, with resumable 5k segments and full validation."""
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
from v34.common import ROOT, allocation, digest, load_plan, sha, write
from v34 import safe_storage
from v34.train import build_runtime
from .train import update

BASE = ROOT / 'alignment/v35'


def runtime_factory(out, plan, inference=False):
    runtime = build_runtime(out, 'cross_view', load_plan('training_plan.json'), inference=inference)
    runtime.initialization.update(v35_method='action_prioritized_auxiliary_projection',
                                  v35_plan_sha256=plan['identity_sha256'])
    write(Path(out) / 'initialization.json', runtime.initialization)
    return runtime


def main():
    parser = ArgumentParser()
    parser.add_argument('--stop', type=int, choices=[5000, 10000, 15000, 20000], required=True)
    args = parser.parse_args()
    plan = json.loads((BASE / 'training_plan.json').read_text())
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    for path, expected in plan['sources'].items():
        assert sha(ROOT / path) == expected, path
    admission = json.loads((BASE / 'training_qualification.json').read_text())
    assert admission['native_zero_exact_parameters_optimizer_rng']
    assert admission['native_zero_exact_update_fields'] and admission['projected_parameters_differ']
    assert admission['all_three_restore_and_inference_passed']
    assert sha(BASE / 'training_qualification.json') == plan['qualification_sha256']
    allocation()
    safe_storage.BASE = BASE
    safe_storage.storage_check(1_000_000_000)
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    label = f'projected_full_to{args.stop:05d}_attempt0'
    out = BASE / 'outputs' / label / 'warm_theia/seed0'
    assert not out.exists(), out
    validation = Windows('validation')
    indices = list(range(2 * len(validation.episodes)))
    assert len(indices) == 142
    resume = None
    if args.stop > 5000:
        previous = BASE / 'outputs' / f'projected_full_to{args.stop - 5000:05d}_attempt0/warm_theia/seed0'
        status = json.loads((previous / 'status.json').read_text())
        assert status['status'] == 'completed' and status['updates_completed'] == args.stop - 5000
        resume = str(previous / f'step_{args.stop - 5000:05d}_locked.pt')

    def factory(destination, mode, seed):
        assert mode == 'warm_theia' and seed == 0
        runtime = runtime_factory(destination, plan)
        for path in plan['sources']:
            target = Path(destination) / 'source_snapshot_complete' / path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / path, target)
        target = checkpoint_destination(Path(destination) / 'smoke_actions.npy')
        (Path(destination) / 'smoke_actions.npy').symlink_to(target)
        return runtime

    def validate(runtime, data, requested):
        return runtime.v34_previous_method.validate(runtime, data, indices)

    original_save, original_load = core.save, core.load

    def save(path, runtime, opt, step, coverage):
        safe_storage.storage_check(150_000_000)
        size = original_save(path, runtime, opt, step, coverage)
        if step % 1000 == 0 or step == args.stop:
            physical = Path(path).resolve()
            locked = physical.with_name(f'step_{step:05d}_locked.pt')
            if not locked.exists():
                os.link(physical, locked)
                link_checkpoint(Path(path).with_name(locked.name), locked)
        return size

    def load(path, runtime, opt=None):
        state = original_load(path, runtime, opt)
        if str(path) == resume:
            assert state['step'] == args.stop - 5000
            measured = validate(runtime, validation, indices)
            write(out / f'validation_{state["step"]:05d}.json', measured)
            write(out / 'resume_origin.json', dict(checkpoint=resume, sha256=sha(resume),
                resumed_step=state['step'], strict_parameter_optimizer_rng_restore=True))
        return state

    reference_path = BASE / 'outputs/projected_smoke16_attempt0/warm_theia/seed0/updates.jsonl'
    reference = [json.loads(line) for line in reference_path.read_text().splitlines()]
    restored = []
    fields = ['sample', 'action_loss', 'alignment_loss', 'auxiliary_loss', 'video_loss', 'grad_norm', 'projection']

    def checked_update(runtime, data, item, index, opt, weight=.1, diagnostic=False):
        row = update(runtime, data, item, index, opt, weight, diagnostic)
        if index < 16:
            assert {key: row[key] for key in fields} == {key: reference[index][key] for key in fields}
        if index >= args.stop:
            restored.append({key: row[key] for key in fields})
            if len(restored) == 2:
                assert restored[0] == restored[1]
                write(out / 'all_loss_restore.json', dict(passed=True, fields=restored[0]))
        if (index + 1) % 1000 == 0 and index + 1 not in [args.stop // 2, args.stop]:
            measured = validate(runtime, validation, indices)
            write(out / f'validation_{index + 1:05d}.json', measured)
            with (out / 'validation_curve.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(step=index + 1,
                    **{key: value for key, value in measured.items() if key != 'samples'})) + '\n')
        return row

    original_write = core.write

    def protocol_write(path, value):
        if Path(path).name == 'protocol.json':
            value.update(head_lr=1e-5, video_or_method_lr=1e-5,
                validation_indices=indices, validation_specs=[validation.spec(i) for i in indices],
                selection='fixed 20000 endpoint; 71 held-out episodes, 142 windows',
                plan_sha256=plan['identity_sha256'], segment_stop=args.stop,
                training_augmentation=None, action_initialization='released C0 native expert')
        original_write(path, value)

    core.BASE, core.Runtime, core.optimizer_for = BASE, factory, optimizer
    core.update, core.validate, core.save, core.load, core.write = checked_update, validate, save, load, protocol_write
    core.run(Namespace(label=label, seed=0, updates=args.stop, resume=resume,
                       small_fit=False, weight=.1), 'warm_theia')


if __name__ == '__main__':
    main()
