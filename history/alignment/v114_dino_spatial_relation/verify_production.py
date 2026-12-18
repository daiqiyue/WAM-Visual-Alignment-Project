"""Independent readback of completed training, selection and checkpoint bytes."""
import json
import math
import os
from pathlib import Path
from statistics import median

from v6.data import Windows
from v33.common import now, sha, write
from v107_action_key_main.helpers import select_checkpoint

from .production import BASE, checked_plan, read


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    plan = checked_plan()
    receipt = BASE/'training_completed.json'
    assert receipt.is_file(), 'No finished 20k arm. Check training_status.json for resource yield.'
    completed = read(receipt)
    result = completed['result']
    assert result == read(completed['result_path']) and sha(completed['result_path']) == completed['result_sha256']
    assert result['status'] == 'finished_spatial_20000_GPU_pending_CPU'
    assert result['plan_sha256'] == plan['identity_sha256']
    assert result['initial_parameters_sha256'] == plan['initial_parameters_sha256']
    assert result['updates'] == plan['updates'] == 20000 and result['teacher_removal_actions_exact']
    calibration = result['calibration']
    assert [row['index'] for row in calibration['windows']] == plan['calibration_indices']
    assert calibration['weight'] == plan['desired_H17_ratio'] * median(row['ratio'] for row in calibration['windows'])
    data = Windows('train')
    step, episodes, windows, sources = 0, set(), set(), {}
    for folder in result['run_dirs']:
        trace = Path(folder)/'updates.jsonl'
        sources[str(trace)] = sha(trace)
        with trace.open() as stream:
            for line in stream:
                row = json.loads(line)
                spec = data.spec(step)
                name = f"episode{spec['episode_index']}:frame{spec['frame']}"
                step += 1
                assert row['step'] == step and row['sample'] == name
                assert row['weight'] == calibration['weight']
                assert all(math.isfinite(row[key]) for key in ('action_loss', 'spatial_affinity_MSE', 'gradient_norm'))
                episodes.add(spec['episode_index'])
                windows.add(name)
    assert step == 20000 and len(episodes) == plan['expected_coverage']['episodes']
    assert len(windows) == plan['expected_coverage']['windows']
    assert set(result['coverage']['episodes']) == episodes and set(result['coverage']['windows']) == windows
    validation = result['validation']
    assert [p['step'] for p in validation if p['scope']=='full'] == [0, *plan['full_validation_steps']]
    assert [p['step'] for p in validation if p['scope']=='short'] == plan['quick_validation_steps']
    for point in validation:
        assert sha(point['path']) == point['sha256']
        raw = read(point['path'])
        expected = plan['full_validation_indices'] if point['scope']=='full' else plan['quick_validation_indices']
        assert [r['index'] for r in raw['samples']] == expected
        assert sum(r['action_FM'] for r in raw['samples'])/len(expected) == point['mean_action_loss']
    kept = result['checkpoints']
    assert [row['step'] for row in kept if row['role']=='milestone'] == plan['save_steps']
    for row in kept:
        cp = row['receipt']
        assert cp['exact_training_resume_available'] and not cp['tensor_or_optimizer_precision_changed']
        assert sha(cp['path']) == cp['sha256'] and Path(cp['path']).stat().st_size == cp['bytes']
        assert row['parameters_optimizer_RNG_exact'] and row['physical_actions_exact']
    selected = select_checkpoint(kept, validation)
    assert selected == result['selected_checkpoint']
    write(BASE/'production_verified.json', dict(utc=now(), CPU_job=os.environ['SLURM_JOB_ID'],
          status='native_DINO_spatial_20000_fit_independently_verified', train_entries=step,
          training_receipt_sha256=sha(receipt), production_plan_sha256=plan['identity_sha256'],
          checkpoint=selected, verified_source_hashes=sources, coverage=result['coverage'],
          same_order_as_native_clean_sampler=True, new_policy_rollouts=0))


if __name__ == '__main__':
    main()
