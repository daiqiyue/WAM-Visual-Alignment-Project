"""Independently verify the geometry qualification and the native-control prefix."""

import json
from pathlib import Path
from statistics import mean
import time

from v33.common import ROOT, now, sha, write
from v110_key_selected_evaluation.dispatch_ood import observe
from v121_adapter_interpolation.evaluation import LIVE


BASE = Path(__file__).resolve().parent
NATIVE = ROOT / 'alignment/v107_action_key_main'
ARMS = ('readout_control', 'aligned_wrist')


def read(path):
    return json.loads(Path(path).read_text())


def history(p, control):
    proof = NATIVE / 'training_review/first5000_completed_7179401.json'
    group = read(NATIVE / 'completed.json')
    assert group['status'] == 'completed_all3_action_key20000_GPU_CPU_verified'
    none = next(r for r in group['results'] if r['arm'] == 'none')
    none_receipt = read(NATIVE / 'none_completed.json')
    assert sha(none_receipt['result']) == none_receipt['sha256']
    raw = read(none_receipt['result'])
    assert raw == none
    assert observe(str(raw['GPU_job'])) == ('COMPLETED', '0:0')
    log = Path(none_receipt['result']).with_name('updates.jsonl')
    first, last = p['train_indices'][0] + 1, p['train_indices'][-1] + 1
    with log.open() as stream:
        old = [r for line in stream if first <= (r := json.loads(line))['step'] <= last]
    assert len(old) == len(control)
    rows = []
    for a, b in zip(old, control, strict=True):
        assert a['step'] == b['index'] + 1 and a['sample'] == b['sample'] and a['auxiliary_KL'] == 0.
        rows.append(dict(index=b['index'], action_exact=a['action_loss'] == b['action_FM'],
                         video_exact=a['video_loss'] == b['video_FM']))
    point = next(r for r in raw['checkpoints'] if r['step'] == 10000)
    assert sha(point['receipt']['path']) == point['receipt']['sha256']
    return dict(trial_training_log_sha256=sha(log), imported_common_5k_proof_sha256=sha(proof),
                old_native_control_10k_checkpoint=point, baseline_reuse_requires_new_budget_and_evaluation_admission=True,
                matched_first_updates=len(rows), exact_action_rows=sum(r['action_exact'] for r in rows),
                exact_video_rows=sum(r['video_exact'] for r in rows), rows=rows,
                boundary='exact observed loss prefix alone does not prove all 5000 updates or matching closed-loop scores')


def verify(path, p):
    r = read(path)
    assert r['status'] == 'completed_matched_clean_geometry_qualification' and r['plan_sha256'] == p['identity_sha256']
    assert r['Plus_images_or_rollouts'] == 0 and r['retained_new_checkpoints'] == 0
    arms = r['arm_results']
    left, right = [arms[arm] for arm in ARMS]
    assert left['initial_head_sha'] == right['initial_head_sha']
    assert left['parameters'] != right['parameters']
    assert all(r['exact_restore'] and r['no_geometry_module_in_inference'] for r in (left, right))
    assert [q['index'] for q in left['trace']] == [q['index'] for q in right['trace']] == p['train_indices']
    assert [q['sample'] for q in left['trace']] == [q['sample'] for q in right['trace']]
    points = [q['proof'] for q in right['trace'] if q['proof']]
    assert points and all(not q['external_direct_gradient'] and min(q['wrist_T0'], q['wrist_T1'], q['video_lora_gradient']) > 0 for q in points)
    matches = []
    for a, b in zip(left['final']['rows'], right['final']['rows'], strict=True):
        assert all(a[k] == b[k] for k in ('index', 'sample', 'episode_index', 'zero_displacement_MSE'))
        matches.append(dict(index=b['index'], action_MAE=b['action_MAE'] - a['action_MAE'],
                            geometry_MSE=b['geometry_MSE'] - a['geometry_MSE']))
    assert [x['index'] for x in matches] == p['clean_validation_indices']
    return dict(utc=now(), status='independently_verified_matched_clean_geometry', source=str(path), source_sha256=sha(path),
                readout_control=left['final']['metrics'], aligned_wrist=right['final']['metrics'], initial=r['initial']['metrics'],
                geometry_lower_count=sum(row['geometry_MSE'] < 0 for row in matches),
                mean_geometry_difference=mean(row['geometry_MSE'] for row in matches),
                matched_validation_differences=matches, gradients=points,
                historical_control=history(p, left['trace']), new_plus_rollouts=0)


def main():
    sub = read(BASE / 'submission.json')
    p = read(BASE / 'plan.json')
    assert sub['plan_sha256'] == p['identity_sha256']
    assert all(sha(path) == value for path, value in p['sources'].items())
    job = sub['stdout'].split(';')[0]
    while True:
        state, code = observe(job)
        if state not in LIVE:
            break
        time.sleep(25)
    if (state, code) != ('COMPLETED', '0:0'):
        write(BASE / f'qualification_terminal_{job}.json', dict(utc=now(), job=job, state=state, exit_code=code))
        return
    result = verify(BASE / f'GPU_{job}/completed.json', p)
    write(BASE / 'qualification_verified.json', result)
    print(result['aligned_wrist'], result['readout_control'], flush=True)


if __name__ == '__main__':
    main()
