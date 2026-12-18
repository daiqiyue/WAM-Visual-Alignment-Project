"""Independently verify emitted training records before closed-loop evaluation."""
import json
import math
import os
from pathlib import Path
from statistics import median

from v33.common import now, sha, write
from v111_scratch_multilayer_head.common import plan as reference_plan
from v111_scratch_multilayer_head.training import indices

from .deployment import pinned_model
from .evaluation_manifest import checked_evaluation
from .train_pair import ARMS, BASE, configuration


def validate_updates(path, config):
    seen = set()
    step = 0
    with path.open() as stream:
        for step, line in enumerate(stream, start=1):
            row = json.loads(line)
            assert row['step'] == step and row['seed'] == 500000 + step - 1
            selected = indices(5000, step - 1, config['batch_windows'])
            assert row['cache_indices'] == selected
            seen.update(selected)
            for arm in ARMS:
                values = row[arm]
                assert values['seed'] == row['seed']
                assert all(math.isfinite(values[key]) for key in ('action_FM', 'gradient_norm'))
            assert row['control']['patch_loss'] is None and math.isfinite(row['grouped_patch']['patch_loss'])
            if step == 1:
                assert row['control']['action_FM'] == row['grouped_patch']['action_FM']
    assert step == config['updates'] and seen == set(range(5000))


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    submitted = json.loads((BASE / 'pair_jobs.json').read_text())
    source = BASE / 'training_completed.json'
    completed = json.loads(source.read_text())
    job = submitted['job']
    assert completed['GPU_job'] == job
    config = configuration(reference_plan())
    manifest, _ = checked_evaluation()
    assert submitted['planned_eval_manifest_sha256'] == sha(BASE / 'evaluation_manifest.json')
    folder = BASE / f'PAIR_{job}'
    trace = folder / 'updates.jsonl'
    validate_updates(trace, config)
    calibration_file = folder / 'gradient_calibration.json'
    calibration = json.loads(calibration_file.read_text())
    assert len(calibration['observations']) == 20
    assert calibration['weight'] == config['desired_adapter_gradient_ratio'] * median(
        row['action_over_patch'] for row in calibration['observations'])
    checkpoints = {}
    for arm in ARMS:
        receipt, _, _, _ = pinned_model(arm, config)
        path = Path(receipt['path'])
        assert receipt['exact_training_resume_available']
        assert path.stat().st_size == receipt['bytes'] and sha(path) == receipt['sha256']
        checkpoints[arm] = receipt['sha256']
    evidence = {}
    for step in config['validate_steps']:
        path = folder / f'validation_{step:05d}.json'
        result = json.loads(path.read_text())
        assert result['control']['samples'] and result['grouped_patch']['samples']
        for arm in ARMS:
            record = result[arm]
            assert record['windows'] == len(record['samples']) == 142 and record['episodes'] == 71
            assert math.isfinite(record['mean_action_loss'])
        assert [row['sample'] for row in result['control']['samples']] == [
            row['sample'] for row in result['grouped_patch']['samples']]
        assert len(result['grouped_patch']['teacher_readout']) == 142
        evidence[str(step)] = dict(sha256=sha(path), action_FM={arm: result[arm]['mean_action_loss'] for arm in ARMS})
    write(BASE / 'training_CPU_verified.json', dict(
        utc=now(), status='completed_matched_training_independent_CPU_verified', CPU_job=os.environ['SLURM_JOB_ID'],
        GPU_job=job, training_receipt_sha256=sha(source), prelocked_evaluation_manifest_sha256=manifest['identity_sha256'],
        verification_source_sha256=sha(__file__), training_trace_sha256=sha(trace),
        checkpoint_sha256=checkpoints, updates_per_arm=config['updates'], validation=evidence, new_rollouts=0))


if __name__ == '__main__':
    main()
