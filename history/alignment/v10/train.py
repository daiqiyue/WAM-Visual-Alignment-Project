"""Independent H8 replay / H17 pilot using the original v7 training arithmetic."""
from argparse import Namespace
import hashlib
import inspect
import json
import os
from pathlib import Path
import shutil
import torch
from v6 import train as core
from v6.data import Windows
from v6.storage import link_checkpoint
from v7.train import optimizer
from .adapters import adapted_update
from .runtime import BASE, WarmRuntime, write

ROOT = BASE.parents[1]
PLAN = None
LAYER = None
PHASE = None


def runtime_factory(out, mode, seed):
    runtime = WarmRuntime(out, mode, seed, alignment_layer=LAYER)
    data = Windows('train'); item = data.get(0); head = runtime.model.action_model
    runtime.model.eval()
    with torch.no_grad():
        features, _ = runtime.action_conditioning_pass(item['current'], 81)
        memories = runtime.memories(features, item['current'])
        assert all(torch.equal(m, features[17]) for m in memories)
        state = torch.from_numpy(item['state'])[None].cuda().to(head.native.dtype)
        torch.manual_seed(82); torch.cuda.manual_seed_all(82)
        with head.routed([features[17]] * 8):
            expected = head.native.predict_action(features[17], state)
        torch.manual_seed(82); torch.cuda.manual_seed_all(82)
        actual = head.predict_action(memories, state)
        assert torch.equal(expected, actual), 'Changed native C0 action initialization'
        reference = json.loads((ROOT / PLAN['H8_reference']['initialization']).read_text())
        assert runtime.initial_head_sha256 == reference['initial_action_and_bridge_sha256']
        write(out / 'initial_parity.json', dict(
            passed=True, memory_exact=True, normalized_action_max_abs_difference=0.,
            native_BF16_noise=True, layers=list(runtime.required_layers),
            initial_action_and_bridge_equal_old_v7=True))
    del features, memories, expected, actual
    config = json.loads((ROOT / 'alignment/v6/storage.json').read_text())
    assets = Path(config['assets_root']) / 'generated_data' / out.relative_to(ROOT)
    assets.mkdir(parents=True, exist_ok=True)
    action_alias = out / 'smoke_actions.npy'
    assert not action_alias.exists() and not action_alias.is_symlink()
    action_alias.symlink_to(assets / 'smoke_actions.npy')
    for name, expected_sha in PLAN['sources'].items():
        source = ROOT / name
        assert hashlib.sha256(source.read_bytes()).hexdigest() == expected_sha, name
        destination = out / 'source_snapshot_complete' / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            assert destination.read_bytes() == source.read_bytes()
        else:
            shutil.copyfile(source, destination)
    if PHASE == 'smoke':
        from .gpu_probe import run
        run(runtime, data, item, out)
    return runtime


def run_plan(plan, phase):
    global PLAN, LAYER, PHASE
    PLAN = plan; PHASE = phase
    torch.set_num_threads(8); torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    core.BASE = BASE; core.Runtime = runtime_factory; core.optimizer_for = optimizer
    adapted, adaptation = adapted_update(inspect.getsource(core.update))
    exec(compile(adapted, 'v10_diagnostic_adapter', 'exec'), core.__dict__)
    original_update, original_write, original_save = core.update, core.write, core.save
    total = plan['updates'][phase]

    def accurate_write(path, value):
        if path.name == 'protocol.json':
            value.update(head_lr=1e-5, video_or_method_lr=1e-5,
                         action_update='C0 frozen base plus rank8 LoRA and residual multi-depth adapters',
                         teacher='unchanged frozen Theia', teacher_alignment_layer=LAYER,
                         changed_factor='auxiliary source layer only',
                         identity_sha256=plan['identity_sha256'], phase=phase,
                         inherit_smoke_weights=False, checkpoint_selection='fixed endpoint',
                         training_augmentation=None, diagnostic_adaptation=adaptation)
        original_write(path, value)
    core.write = accurate_write

    def retained_save(path, runtime, opt, step, coverage):
        size = original_save(path, runtime, opt, step, coverage)
        if step in {total // 2, total}:
            target = Path(path).resolve()
            locked = target.with_name(f'step_{step:05d}_locked.pt')
            if not locked.exists():
                os.link(target, locked)
            else:
                assert locked.read_bytes() == target.read_bytes()
            alias = Path(path).with_name(locked.name)
            if not alias.exists():
                link_checkpoint(alias, locked)
        return size
    core.save = retained_save
    prefix = [json.loads(line) for line in (ROOT / plan['H8_reference']['updates']).read_text().splitlines()]
    fields = ['sample', 'task_index', 'episode_index', 'action_loss', 'alignment_loss',
              'video_loss', 'grad_norm', 'alignment_weight']

    def instrumented_update(runtime, data, item, index, opt, weight=.1, diagnostic=False):
        row = original_update(runtime, data, item, index, opt, weight, diagnostic)
        out = Path(runtime.out) if hasattr(runtime, 'out') else core.BASE / 'outputs' / current_label / 'warm_theia/seed0'
        if diagnostic:
            row['diagnostics']['teacher_alignment_layer'] = runtime.teacher_alignment_layer
        if phase == 'smoke' and LAYER == 8 and index < total:
            expected = prefix[index]
            actual_fields = {k: row[k] for k in fields}
            expected_fields = {k: expected[k] for k in fields}
            assert actual_fields == expected_fields, ('Old H8 prefix changed', index + 1, actual_fields, expected_fields)
            if index + 1 == total:
                write(out / 'H8_prefix_replay.json', dict(
                    passed=True, exact_updates=total, fields=fields,
                    reference=plan['H8_reference'], same_original_C0=True))
        if phase == 'full' and index < plan['updates']['smoke']:
            smoke = BASE / 'outputs' / plan['labels']['smoke_H17'] / 'warm_theia/seed0/updates.jsonl'
            reference = json.loads(smoke.read_text().splitlines()[index])
            assert all(row[k] == reference[k] for k in fields), ('H17 smoke prefix changed', index + 1)
        if index == total:
            values = {k: row[k] for k in fields}
            if not hasattr(runtime, 'v10_restore_expected'):
                runtime.v10_restore_expected = values
            else:
                assert runtime.v10_restore_expected == values, 'Restored all-loss update differs'
                write(out / 'restore_loss_checks.json', dict(
                    passed=True, fields=fields, same_sample_and_all_losses=True,
                    parameter_check_is_in_native_core=True))
        return row
    core.update = instrumented_update
    layers = [8, 17] if phase == 'smoke' else [17]
    for layer in layers:
        LAYER = layer
        current_label = plan['labels'][f'smoke_H{layer}'] if phase == 'smoke' else plan['labels']['full']
        core.run(Namespace(label=current_label, seed=0, updates=total,
                           resume=None, small_fit=False, weight=.1), 'warm_theia')
