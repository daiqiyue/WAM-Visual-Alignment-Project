"""Reuse the tested v9 train/save/restore orchestration, not its objective."""
from pathlib import Path
import hashlib
import json
import shutil
import torch
from v6.data import Windows
from v7.train import checked_runtime
from v9 import train as proven
from .runtime import Runtime, BASE
from .objective import update, validate

ROOT = BASE.parents[1]
ACTIVE_PLAN = None
PHASE = None


def factory(out, mode, seed):
    if mode == 'augmentation_only':
        runtime = checked_runtime(out, 'warm_baseline', seed)
        runtime.mode = mode
        runtime.initialization.update(mode=mode, v11_control_replay=True)
        proven.core.write(out / 'initialization.json', runtime.initialization)
    else:
        runtime = Runtime(out, mode, seed)
        item = Windows('train').get(0); head = runtime.model.action_model
        runtime.model.eval()
        with torch.no_grad():
            features, _ = runtime.action_conditioning_pass(item['current'], 81)
            memories = runtime.memories(features, item['current'])
            assert all(torch.equal(m, features[17]) for m in memories)
            state = torch.from_numpy(item['state'])[None].cuda().to(head.native.dtype)
            torch.manual_seed(82); torch.cuda.manual_seed_all(82)
            with head.routed([features[17]] * 8): expected = head.native.predict_action(features[17], state)
            torch.manual_seed(82); torch.cuda.manual_seed_all(82)
            actual = head.predict_action(memories, state)
            assert torch.equal(expected, actual)
            proven.core.write(out / 'initial_parity.json', dict(passed=True, memory_exact=True,
                normalized_action_max_abs_difference=0., native_BF16_noise=True, layers=list(runtime.required_layers)))
    expected = json.loads((ROOT / ACTIVE_PLAN['control_reference']['initialization']).read_text())
    assert runtime.initial_head_sha256 == expected['initial_action_and_bridge_sha256']
    runtime.v9_output = Path(out)  # Compatibility field of the frozen orchestration.
    config = json.loads((ROOT / 'alignment/v6/storage.json').read_text())
    assets = Path(config['assets_root']) / 'generated_data' / Path(out).relative_to(ROOT)
    assets.mkdir(parents=True, exist_ok=True)
    alias = Path(out) / 'smoke_actions.npy'; assert not alias.exists() and not alias.is_symlink()
    alias.symlink_to(assets / 'smoke_actions.npy')
    for name, expected_sha in ACTIVE_PLAN['sources'].items():
        source = ROOT / name; assert hashlib.sha256(source.read_bytes()).hexdigest() == expected_sha
        dest = Path(out) / 'source_snapshot_complete' / name; dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
    return runtime


def run_plan(plan, phase):
    global ACTIVE_PLAN, PHASE
    ACTIVE_PLAN = plan; PHASE = phase
    proven.BASE = BASE; proven.runtime_factory = factory
    proven.validate = validate
    proven.MODES = ['augmentation_only', 'teacher_anchored'] if phase == 'smoke' else ['teacher_anchored']
    reference = [json.loads(s) for s in (ROOT / plan['control_reference']['updates']).read_text().splitlines()]
    fields = ['sample', 'task_index', 'episode_index', 'action_loss', 'clean_action_loss',
              'augmented_action_loss', 'alignment_loss', 'video_loss', 'alignment_weight', 'grad_norm']

    def checked_update(runtime, data, item, index, opt, weight=.1, diagnostic=False):
        row = update(runtime, data, item, index, opt, weight, diagnostic)
        if phase == 'smoke' and runtime.mode == 'augmentation_only' and index < 16:
            assert all(row[k] == reference[index][k] for k in fields), ('Old v8 control differs', index + 1)
            if index == 15: proven.core.write(runtime.v9_output / 'old_control_prefix.json', dict(passed=True, exact_updates=16, fields=fields))
        return row

    proven.update = checked_update
    original_write = proven.core.write

    def accurate_write(path, value):
        if path.name == 'protocol.json':
            control = path.parent.parent.name == 'augmentation_only'
            value.update(experiment='v11_clean_teacher_augmented_student',
                         alignment_target='unused clean-student diagnostic only' if control else 'frozen clean real Theia current/first-future patch targets',
                         auxiliary_student='augmented forward H17 used by action',
                         online_teacher=False, teacher_source_layer=17, teacher='none' if control else 'same Theia as v10',
                         action_training='half clean plus half exact v8-augmented FM; original clean video FM',
                         training_augmentation='exact v8 photometric/noise function; nominal geometry identity')
        original_write(path, value)

    proven.core.write = accurate_write
    proven.run_plan(plan, phase)
