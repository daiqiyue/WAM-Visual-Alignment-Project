"""Existing v12 objective with one calibrated coefficient and separate outputs."""
from argparse import Namespace
import json
import os
from pathlib import Path
import shutil
import torch
from v6 import train as core
from v6.storage import link_checkpoint
from v7.train import checked_runtime, optimizer
from v12.driver import configure as parent_configure
from v12.objective import update as original_update, validate
from .prepare import BASE, ROOT, sha


def configure(runtime, plan):
    runtime = parent_configure(runtime, 'action_readout_consistency')
    runtime.initialization.update(v13_plan_sha256=plan['identity_sha256'],
                                  v13_alignment_coefficient=plan['coefficient'])
    return runtime


def run(plan, phase):
    torch.set_num_threads(8); torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    original_write, original_save = core.write, core.save
    total = plan['updates'][phase]

    def runtime_factory(out, mode, seed):
        value = configure(checked_runtime(out, 'warm_baseline', seed), plan)
        expected = json.loads((ROOT / plan['reference_initialization']).read_text())
        assert value.initial_head_sha256 == expected['initial_action_and_bridge_sha256']
        original_write(out / 'initialization.json', value.initialization)
        config = json.loads((ROOT / 'alignment/v6/storage.json').read_text())
        assets = Path(config['assets_root']) / 'generated_data' / out.relative_to(ROOT)
        assets.mkdir(parents=True, exist_ok=True)
        alias = out / 'smoke_actions.npy'; assert not alias.exists() and not alias.is_symlink()
        alias.symlink_to(assets / 'smoke_actions.npy')
        for name, expected_hash in plan['sources'].items():
            source = ROOT / name; assert sha(source) == expected_hash
            destination = out / 'source_snapshot_complete' / name
            destination.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(source, destination)
        return value

    def write(path, value):
        if path.name == 'protocol.json':
            value.update(head_lr=1e-5, video_or_method_lr=1e-5,
                effective_alignment_weight=plan['coefficient'], v13_plan_sha256=plan['identity_sha256'],
                differences_from_v12=['alignment coefficient only'],
                action_scope='unchanged C0 frozen base, rank8 action/video LoRA and residual bridge',
                teacher='moving detached clean student readout; no external teacher', inherit_smoke_weights=False)
        if path.name == 'validation_00000.json':
            reference = json.loads((ROOT / plan['reference_initial_validation']).read_text())
            for key in ['mean_action_loss', 'mean_augmented_action_loss', 'mean_alignment_loss']:
                assert value[key] == reference[key], (key, value[key], reference[key])
            assert [r['sample'] for r in value['samples']] == [r['sample'] for r in reference['samples']]
        original_write(path, value)

    def retained_save(path, runtime, optimizer, step, coverage):
        size = original_save(path, runtime, optimizer, step, coverage)
        if step in [total // 2, total]:
            target = path.resolve(); locked = target.parent / f'step_{step:05d}_locked.pt'
            if not locked.exists(): os.link(target, locked)
            alias = path.parent / locked.name
            if not alias.exists(): link_checkpoint(alias, locked)
        return size

    expected_restore = None
    def update(runtime, data, item, index, optimizer, weight, diagnostic=False):
        nonlocal expected_restore
        assert weight == plan['coefficient']
        row = original_update(runtime, data, item, index, optimizer, weight, diagnostic)
        if diagnostic and index == 0:
            ratio = row['diagnostics']['weighted_auxiliary_to_action_H17_gradient_ratio']
            expected = plan['expected_initial_H17_gradient_ratio']
            assert abs(ratio - expected) <= 2e-5 * expected, (ratio, expected)
        fields = ['sample', 'action_loss', 'clean_action_loss', 'augmented_action_loss',
                  'alignment_loss', 'video_loss', 'grad_norm', 'augmentation', 'alignment_weight']
        if phase == 'full' and index < plan['updates']['smoke']:
            reference = BASE / 'outputs' / plan['labels']['smoke'] / plan['mode'] / 'seed0/updates.jsonl'
            expected = json.loads(reference.read_text().splitlines()[index])
            assert all(row[k] == expected[k] for k in fields), ('Smoke prefix', index)
        if index == total:
            current = {k: row[k] for k in fields}
            if expected_restore is None: expected_restore = current
            else:
                assert current == expected_restore, 'All losses and augmentations must restore exactly'
                write(BASE / 'outputs' / plan['labels'][phase] / plan['mode'] / 'seed0/restore_loss_checks.json',
                      dict(passed=True, fields=fields, same_augmentation_and_all_losses=True))
        return row

    core.BASE = BASE; core.Runtime = runtime_factory; core.optimizer_for = optimizer
    core.validate = validate; core.update = update; core.write = write; core.save = retained_save
    core.run(Namespace(label=plan['labels'][phase], seed=0, updates=total,
                       resume=None, small_fit=False, weight=plan['coefficient']), plan['mode'])
