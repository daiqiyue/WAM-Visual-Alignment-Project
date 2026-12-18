"""CPU-only admission of finite correctness qualification, not long training."""
import ast
import json
import os
import subprocess
from pathlib import Path
from v6.data import Windows
from v34 import safe_storage
from .common import ROOT, BASE, ARMS, plan, now, write


def main():
    identity = plan()
    assert not identity['main_training_admitted'] and identity['max_new_rollouts'] == 0
    for name in identity['sources']:
        if name.endswith('.py'):
            ast.parse((ROOT / name).read_text(), filename=name)
    proof = json.loads((ROOT / identity['readonly_probe']).read_text())
    assert proof['status'] == 'completed_readonly_GPU_kinematic_attention_probe'
    assert proof['new_optimizer_updates'] == proof['new_rollouts'] == 0
    assert proof['all_trainable_parameters_unchanged'] and proof['native_forward_and_RNG_exact']
    assert proof['teacher_object_absent_from_runtime_inference']
    assert proof['coefficient_bounds_ok']
    assert identity['attention_weight'] == proof['coefficient_calibrated_on_clean_train_only']
    assert len(proof['training_gradient_rows']) == 16 and len(proof['heldout_readouts']) == 20
    for row in proof['training_gradient_rows']:
        assert row['target_projection']['in_image'] and row['target_projection']['future_valid']
        assert row['attention_contract']['context_reconstruction_relative_RMS'] < .02
        assert row['action_native_exact']
        assert row['RNG_native_exact']
        assert row['semantic_gradient']['video'] > 0
        assert row['semantic_gradient']['action_and_readers'] > 0
    raw = subprocess.check_output(['sacct', '-j', str(proof['GPU_job']), '-n', '-P',
                                   '--format=JobIDRaw,State,ExitCode,ElapsedRaw'], text=True, timeout=45)
    state = next(line.split('|') for line in raw.splitlines() if line.split('|')[0] == str(proof['GPU_job']))
    assert state[1:3] == ['COMPLETED', '0:0']
    train, validation = Windows('train'), Windows('validation')
    assert len(train.episodes) == 308 and len(validation.episodes) == 71
    assert not ({e['episode_index'] for e in train.episodes} & {e['episode_index'] for e in validation.episodes})
    for arm in ARMS:
        for stage in ['smoke16', 'smallfit512']:
            assert not (BASE / 'outputs' / f'{arm}_{stage}_attempt0').exists()
    assert identity['existing_pipeline_forecast_upper_bytes'] + identity['qualification_storage_reserve_bytes'] < 400_000_000_000
    safe_storage.BASE = BASE
    actual = safe_storage.storage_check(identity['qualification_storage_reserve_bytes'])
    write(BASE / 'preflight_completed.json', dict(
        status='completed', utc=now(), CPU_job=os.environ['SLURM_JOB_ID'],
        plan_sha256=identity['identity_sha256'], readonly_GPU_job=proof['GPU_job'],
        readonly_GPU_elapsed_seconds=int(state[3]), train_episodes=308, validation_episodes=71,
        actual_storage=actual, conditional_forecast_including_qualification_bytes=
        identity['existing_pipeline_forecast_upper_bytes'] + identity['qualification_storage_reserve_bytes'],
        qualification_only=True, main_training_admitted=False, new_rollouts=0))
    print('Qualification admitted by completed readonly native-interface probe and CPU checks; no main training admission.')


if __name__ == '__main__':
    main()
