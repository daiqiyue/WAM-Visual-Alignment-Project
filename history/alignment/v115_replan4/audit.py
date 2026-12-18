"""Independently verify action starts and report paired outcomes."""
import csv
import json
import os
from pathlib import Path

import numpy as np

from expanded_plus.environment import hash_array
from v33.common import now, sha, write
from v94_parallel_predictive_evaluation.result_audit.audit import paired
from v100_native_relation_evaluation.audit import check_trial
from .common import ASSETS, BASE, checked, read, seeds


def audit_one(row, plan, summary):
    case = row['case']
    old = Path(row['old_metadata'])
    old_trace = old.parent / 'action_trace.jsonl'
    assert sha(old) == row['old_metadata_sha256'] and sha(old_trace) == row['old_trace_sha256']
    model = dict(arm='none', sha256=plan['baseline_checkpoint_sha256'])
    reference = check_trial(old.parent, case, model, plan['baseline_protocol_sha256'])
    dest = ASSETS / 'rollouts' / case['suite'] / case['case_id']
    path = dest / 'metadata.json'
    r = read(path)
    assert summary['metadata'] == str(path) and summary['success'] is r['success'] and summary['steps'] == r['steps']
    assert r['status'] == 'completed' and not r['exceptions'] and type(r['success']) is bool and r['replan_steps'] == 4
    assert r['plan_sha256'] == plan['identity_sha256'] and r['trained_checkpoint_sha256'] == model['sha256']
    assert r['case_id'] == case['case_id'] and 0 < r['steps'] <= 520
    assert r['termination_reason'] in ('simulator_success', 'simulator_done', '520_step_limit')
    assert (r['termination_reason'] == 'simulator_success') == r['success']
    if r['termination_reason'] == '520_step_limit':
        assert r['steps'] == 520
    reset = read(dest / 'reset.json')
    assert reset['counter'] == reset['action_chunk_index'] == reset['reference_cache_entries_after'] == 0
    assert reset['RNG_seed'] == 7
    guard = read(dest / 'start_guard.json')
    assert guard['passed'] and guard['actual'] == guard['expected'] == read(case['canonical_start_reference'])
    assert hash_array(np.load(dest / 'initial_sim_state.npy', allow_pickle=False)) == guard['actual']['post_warmup_simulator_state_sha256']
    traces = [json.loads(line) for line in (dest / 'action_trace.jsonl').read_text().splitlines()]
    assert r['resident_model_chunks'] == len(traces) == (r['steps']+3)//4
    for i, x in enumerate(traces):
        assert x['chunk'] == i and x['first_executed_step'] == 4*i
        assert (x['video_seed'], x['action_seed']) == seeds(i) and len(x['predicted_sha256']) == 64
    assert traces[0]['predicted_sha256'] == row['old_first_action_sha256'] == guard['first_predicted_action_sha256']
    executed = np.load(dest / 'actions.npy', allow_pickle=False)
    incumbent = np.load(old.parent / 'actions.npy', allow_pickle=False)
    prefix = min(4, len(executed), len(incumbent))
    assert executed.shape == (r['steps'], 7) and np.isfinite(executed).all() and prefix == 4
    assert np.isin(executed[:, 6], [-1, 1]).all() and np.array_equal(executed[:4], incumbent[:4])
    video = dest / 'simulator_rollout.mp4'
    assert video.is_file() and video.stat().st_size > 0
    return dict(case_id=case['case_id'], task_index=case['task_index'], category=case['category'], suite=case['suite'],
                reference8_success=reference['success'], replan4_success=int(r['success']), reference8_steps=reference['steps'],
                replan4_steps=r['steps'], reference8_actions=reference['action_chunks'], replan4_actions=len(traces),
                initial_prefix_exact=True, reference8_video=reference['video'], replan4_video=str(video),
                checkpoint_sha256=model['sha256'], actual_GPU_job=r['GPU_job'], artifact_sha256=sha(path))


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    plan, _ = checked()
    rows = []
    for shard in (0, 1):
        s = read(BASE / 'evaluation/four' / f'shard{shard}/status.json')
        assert s['status'] == 'completed' and s['renderer_preflight']['all_four_exact']
        assert s['plan_sha256'] == plan['identity_sha256'] and s['checkpoint_sha256'] == plan['baseline_checkpoint_sha256']
        selected = plan['cases'][shard*20:(shard+1)*20]
        index = {r['case_id']: r for r in s['results']}
        assert len(index) == len(s['results']) == 20
        rows.extend(audit_one(r, plan, index[r['case']['case_id']]) for r in selected)
    assert len(rows) == len({r['case_id'] for r in rows}) == 40
    report = []
    for category in ['Clean', 'Light Conditions', 'Background Textures', 'Sensor Noise', 'OOD']:
        selected = [r for r in rows if r['suite'] == 'plus'] if category == 'OOD' else [r for r in rows if r['category'] == category]
        assert len(selected) == (30 if category == 'OOD' else 10)
        as_arms = [dict(r, arm=arm, success=r[f'{arm}_success']) for r in selected for arm in ('reference8', 'replan4')]
        report.append(dict(category=category, successes_8=sum(r['reference8_success'] for r in selected),
                           successes_4=sum(r['replan4_success'] for r in selected), **paired(as_arms, 'reference8', 'replan4')))
    out = BASE / 'results'
    out.mkdir(exist_ok=False)
    path = out / 'paired_trials.csv'
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write(out / 'summary.json', dict(status='completed_40_case_paired_development', utc=now(), CPU_job=os.environ['SLURM_JOB_ID'],
          plan_sha256=plan['identity_sha256'], checkpoint_sha256=plan['baseline_checkpoint_sha256'],
          unique_paired_cases=len(rows), optimizer_updates=0, pairs_sha256=sha(path), scope=plan['scope'], results=report))


if __name__ == '__main__':
    main()
