"""Audit both actual update sequences and recompute the offline decision."""

import json
import math
from statistics import mean
import subprocess
import sys

from v33.common import ROOT, digest, now, sha, write
from .qualify import ARMS, BASE, PLAN, STEPS, read


def audit(job):
    fields = subprocess.check_output(['sacct', '-X', '-n', '-P', '-j', job, '-o',
                                      'JobID,State,ExitCode,ElapsedRaw'], text=True).strip().split('|')
    assert fields[:3] == [job, 'COMPLETED', '0:0']
    plan = read(PLAN)
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    assert all(sha(ROOT / name) == expected for name, expected in plan['sources'].items())
    work = BASE / f'GPU_{job}'
    result = read(work / 'completed.json')
    assert result['job'] == job and result['plan'] == plan['identity_sha256']
    assert result['base_5k_sha256'] == plan['base_5k_sha256']
    assert result['no_new_rollouts'] and result['no_shared_writes'] and result['policy_input_original_RGB']
    assert tuple(result['results']) == ARMS
    initial = read(work / 'initial.json')
    assert initial['weight'] > 0 and len(initial['calibration']) == len(plan['train_calibration'])
    assert all(min(r['clean'], r['aux']) > 0 for r in initial['calibration'])
    keys = [r['key'] for r in initial['validation']['rows']]
    assert len(set(keys)) == len(keys) == len(plan['validation']) == 142
    assert len({k.split(':', 1)[0] for k in keys}) == 71
    metrics = {}
    for arm in ARMS:
        entry = result['results'][arm]
        path = work / f'{arm}_updates.jsonl'
        assert entry['update_sha256'] == sha(path) and all(entry['checkpoint_exact'].values())
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        assert len(rows) == entry['updates'] == len(plan['train']) == STEPS
        for row, fixed in zip(rows, plan['train'], strict=True):
            assert row['key'] == fixed['reference']['key'] and row['step'] == 1 + fixed['index']
            assert fixed['window']['split'] == 'train'
            if arm == ARMS[0]:
                assert row['auxiliary'] is None and row['evidence'] is None
                assert all(row[k] == fixed['reference'][k] for k in ('action', 'video'))
            else:
                assert row['auxiliary'] >= 0 and math.isfinite(row['auxiliary'])
        evidence = [r['evidence'] for r in rows if r['evidence'] is not None]
        if arm == ARMS[1]:
            probe, = evidence
            assert probe == entry['gradient'] and probe['video_lora_gradient'] > 0
            assert probe['dropped_patches'] == 28 and probe['original_action_noise_and_time_exact']
            assert probe['only_current_wrist_aux_direct_gradient']
        held = entry['validation']
        assert [r['key'] for r in held['rows']] == keys
        metrics[arm] = {k: mean(r[k] for r in held['rows']) for k in ('action_fm', 'mask_velocity_mse', 'mae', 'first_four')}
        assert metrics[arm] == held['metrics'] and all(math.isfinite(v) for v in metrics[arm].values())
    native, candidate = (metrics[arm] for arm in ARMS)
    assert len({r['weight_fingerprint'] for r in result['results'].values()}) == len(ARMS)
    qualified = candidate['mask_velocity_mse'] < native['mask_velocity_mse'] and all(
        candidate[key] <= 1.05 * native[key] for key in ('mae', 'first_four'))
    output = BASE / 'verified.json'
    assert not output.exists()
    write(output, dict(utc=now(), job=job, gpu_seconds=int(fields[3]), updates_per_arm=STEPS,
                      qualified_offline=qualified, new_rollouts=0, initial=initial['validation']['metrics'],
                      arms=metrics, weight=initial['weight'], receipt_sha256=sha(work / 'completed.json')))
    print(metrics, 'qualified_offline=', qualified, flush=True)


if __name__ == '__main__':
    audit(sys.argv[1])
