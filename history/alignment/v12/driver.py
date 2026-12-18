"""Reuse exact v9 checkpoint/RNG/optimizer recovery, with v12 explicit bindings."""
from pathlib import Path
import hashlib
import json
import shutil
from v7.train import checked_runtime
from v9 import train as proven
from .objective import update, validate

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
ACTIVE_PLAN = None


def configure(runtime, mode):
    assert mode == 'action_readout_consistency'
    runtime.mode = mode
    runtime.initialization.update(mode=mode,
        v12_sources={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in [BASE / 'driver.py', BASE / 'readout.py', BASE / 'objective.py']},
        consistency_target='stop-gradient clean student action-conditioned visual readouts, native cross blocks0,2,..14',
        train_action_objective='half clean FM plus half exact v8 augmented FM, same action noise and time',
        unchanged_native_action_token_positions=True, no_external_teacher_or_projector=True)
    return runtime


def factory(out, mode, seed):
    runtime = configure(checked_runtime(out, 'warm_baseline', seed), mode)
    proven.core.write(out / 'initialization.json', runtime.initialization)
    expected = json.loads((ROOT / ACTIVE_PLAN['control_reference']['initialization']).read_text())
    assert runtime.initial_head_sha256 == expected['initial_action_and_bridge_sha256']
    runtime.v9_output = Path(out)  # Frozen orchestration's compatibility field.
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
    global ACTIVE_PLAN
    ACTIVE_PLAN = plan
    proven.BASE = BASE; proven.runtime_factory = factory; proven.validate = validate
    proven.MODES = ['action_readout_consistency']; proven.update = update
    original_write = proven.core.write

    def accurate_write(path, value):
        if path.name == 'protocol.json':
            value.update(experiment='v12_action_conditioned_visual_readout_consistency',
                alignment_target='stop-gradient clean student native attention reads; no external teacher',
                auxiliary_student='augmented attention updates after output projection/native dropout, before residual addition',
                auxiliary_blocks=list(range(0, 16, 2)), auxiliary_tokens='trailing8 actions; exclude original prepended state',
                auxiliary_metric='per-action-token relative MSE; same v8 formula and coefficient0.1',
                teacher='none', online_teacher=False,
                alignment_affects='video/bridge and native action attention LoRA; inference architecture unchanged',
                action_training='half clean plus half exact v8-augmented FM; original clean video FM',
                training_augmentation='exact v8 photometric/noise function; nominal geometry identity')
        if path.name == 'validation_00000.json':
            original = json.loads((ROOT / plan['control_reference']['initial_validation']).read_text())
            for key in ['mean_action_loss', 'mean_augmented_action_loss']:
                assert value[key] == original[key], ('Initial C0 action validation differs', key)
            assert [r['sample'] for r in value['samples']] == [r['sample'] for r in original['samples']]
        original_write(path, value)

    proven.core.write = accurate_write
    proven.run_plan(plan, phase)
