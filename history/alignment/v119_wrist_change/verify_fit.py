"""Independently prove retained updates, fixed clean validation and exact saved state."""
from argparse import ArgumentParser
import json
import math
from pathlib import Path
from statistics import median

from v6.data import Windows
from v33.common import now, sha, write
from v117_wrist_spatial.production import read

from .production import ASSETS, BASE, checked_plan


def verify(end):
    plan = checked_plan()
    source = BASE/f'stage_{end:05d}.json'
    result = read(source)
    assert result['status'] == 'completed_stage_pending_CPU' and result['step'] == end == result['segment_target']
    assert result['plan_sha256'] == plan['identity_sha256'] and result['teacher_removed_actions_exact']
    assert not result['new_rollouts']
    assert read(Path(result['run_dirs'][-1])/source.name) == result
    assert result['run_dirs'][-1] == str(BASE/f"RUN_{result['GPU_job']}")
    cal = result['calibration']
    assert cal['chosen_from_clean_only'] and [r['index'] for r in cal['windows']] == plan['calibration_indices']
    assert cal['weight'] == plan['desired_H17_ratio'] * median(r['ratio'] for r in cal['windows'])
    training = Windows('train')
    index = 0
    episodes, distinct, diagnostics, traces = set(), set(), [], {}
    for folder in result['run_dirs']:
        path = Path(folder)/'updates.jsonl'
        traces[str(path)] = sha(path)
        with path.open() as lines:
            for line in lines:
                row = json.loads(line)
                spec = training.spec(index)
                index += 1
                expected = f"episode{spec['episode_index']}:frame{spec['frame']}"
                assert row['step'] == index and row['sample'] == expected and cal['weight'] == row['weight']
                assert all(math.isfinite(row[k]) for k in ('action_loss', 'spatial_affinity_MSE', 'gradient_norm'))
                evidence = row['diagnostics']
                if evidence:
                    assert evidence['auxiliary_to_video_LoRA'] > 0 and not evidence['GT_future_in_actor']
                    diagnostics.append(index)
                episodes.add(spec['episode_index'])
                distinct.add(expected)
    assert index == end and diagnostics == ([1, 5000, 20000] if end==20000 else [1, 5000])
    assert set(result['coverage']['episodes']) == episodes and set(result['coverage']['windows']) == distinct
    validation = result['validation']
    for scope, schedule, indices in (
        ('full', [0, *plan['full_validation_steps']], plan['full_validation_indices']),
        ('short', plan['quick_validation_steps'], plan['quick_validation_indices']),
    ):
        points = [p for p in validation if p['scope']==scope]
        assert [p['step'] for p in points] == [t for t in schedule if t<=end]
        for point in points:
            path = Path(point['path'])
            assert sha(path) == point['sha256']
            rows = read(path)['samples']
            assert [x['index'] for x in rows] == indices
            assert sum(x['action_FM'] for x in rows)/len(rows) == point['mean_action_loss']
    record = result['checkpoint']
    receipt = record['receipt']
    file = Path(receipt['path']).resolve()
    assert file.is_relative_to(ASSETS.resolve()) and record['step']==end and record['role']=='milestone'
    assert record['exact_optimizer_rng_parameter_restore'] and record['exact_actions_after_restore']
    assert receipt['exact_training_resume_available'] and not receipt['tensor_or_optimizer_precision_changed']
    assert sha(file) == receipt['sha256'] and file.stat().st_size == receipt['bytes']
    write(BASE/f'verified_{end:05d}.json',dict(utc=now(),status='actual_weighted_wrist_fit_verified',updates=end,
          GPU_job=result['GPU_job'], receipt_sha256=sha(source), plan_sha256=plan['identity_sha256'],
          checkpoint=receipt, episodes=len(episodes), distinct_windows=len(distinct), validation=validation,
          gradient_check_steps=diagnostics, trace_sha256=traces, new_rollouts=0))


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('step', type=int, choices=(5000, 20000))
    verify(parser.parse_args().step)
