"""Verify all real optimizer records, clean validation and checkpoint selection."""
import json
import math
import os
from pathlib import Path
from statistics import median

from v6.data import Windows
from v33.common import now, sha, write
from v107_action_key_main.helpers import select_checkpoint

from .production import BASE, checked_plan, read


def verify():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    p = checked_plan()
    receipt = BASE / 'training_completed.json'
    complete = read(receipt)
    result = complete['result']
    assert sha(complete['result_path']) == complete['result_sha256'] and read(complete['result_path']) == result
    assert result['status'] == 'finished_wrist_20000_GPU_pending_CPU' and result['plan_sha256'] == p['identity_sha256']
    assert result['initial_parameters_sha256'] == p['initial_parameters_sha256'] and result['teacher_removal_actions_exact']
    assert result['updates'] == p['updates'] == 20000
    calibration = result['calibration']
    assert calibration['chosen_from_clean_only'] and [r['index'] for r in calibration['windows']] == p['calibration_indices']
    assert calibration['weight'] == p['desired_H17_ratio'] * median(r['ratio'] for r in calibration['windows'])
    data = Windows('train')
    step, episodes, distinct, traces, checks = 0, set(), set(), {}, []
    for run in result['run_dirs']:
        file = Path(run) / 'updates.jsonl'
        traces[str(file)] = sha(file)
        with file.open() as stream:
            for line in stream:
                row = json.loads(line)
                spec = data.spec(step)
                step += 1
                key = f"episode{spec['episode_index']}:frame{spec['frame']}"
                assert row['step'] == step and row['sample'] == key and row['weight'] == calibration['weight']
                assert all(math.isfinite(row[k]) for k in ('action_loss', 'spatial_affinity_MSE', 'gradient_norm'))
                check = row['diagnostics']
                if check:
                    assert not check['GT_future_in_actor'] and check['auxiliary_to_video_LoRA'] > 0
                    checks.append(step)
                episodes.add(spec['episode_index'])
                distinct.add(key)
    assert step == p['updates'] and checks == [1, *p['save_steps']]
    assert set(result['coverage']['episodes']) == episodes and len(episodes) == p['expected_coverage']['episodes']
    assert set(result['coverage']['windows']) == distinct and len(distinct) == p['expected_coverage']['windows']
    for scope, steps, indices in (
        ('full', [0, *p['full_validation_steps']], p['full_validation_indices']),
        ('short', p['quick_validation_steps'], p['quick_validation_indices']),
    ):
        validation = [point for point in result['validation'] if point['scope'] == scope]
        assert [r['step'] for r in validation] == steps
        for point in validation:
            assert sha(point['path']) == point['sha256']
            raw = read(point['path'])['samples']
            assert [x['index'] for x in raw] == indices
            assert sum(x['action_FM'] for x in raw)/len(indices) == point['mean_action_loss']
    checkpoints = result['checkpoints']
    assert [r['step'] for r in checkpoints if r['role'] == 'milestone'] == p['save_steps']
    for row in checkpoints:
        cp = row['receipt']
        assert row['parameters_optimizer_RNG_exact'] and row['physical_actions_exact']
        assert cp['exact_training_resume_available'] and not cp['tensor_or_optimizer_precision_changed']
        assert sha(cp['path']) == cp['sha256'] and Path(cp['path']).stat().st_size == cp['bytes']
    selected = select_checkpoint(checkpoints, result['validation'])
    assert selected == result['selected_checkpoint']
    write(BASE / 'production_verified.json', dict(utc=now(), CPU_job=os.environ['SLURM_JOB_ID'],
          status='native_DINO_wrist_20000_fit_independently_verified', train_entries=step,
          production_plan_sha256=p['identity_sha256'], training_receipt_sha256=sha(receipt),
          checkpoint=selected, coverage=result['coverage'], trace_sha256=traces,
          verified_clean_video_gradient_steps=checks, new_policy_rollouts=0))


if __name__ == '__main__':
    verify()
