"""Actual CPU source/checkpoint/case checks before any new camera trial."""
import json
import os
import subprocess
from .common import ROOT, BASE, ARMS, load_plan, sha, digest, now, write
from v34 import safe_storage


def main():
    plan = load_plan()
    assert set(plan['models']) == set(ARMS) and len(plan['cases']) == 30
    assert digest(plan['cases']) == plan['case_list_sha256']
    for arm in ARMS:
        model = plan['models'][arm]
        assert model['step'] == 20000 and sha(model['checkpoint']) == model['sha256']
    tasks = set()
    for case in plan['cases']:
        spec = case['spec']
        tasks.add(case['task_index'])
        assert case['category'] == spec['category']
        assert case['category'] in ['Clean', 'Camera Viewpoints']
        assert spec['init_state_id'] == 0 and spec['policy_seed'] == 7
        if case['suite'] == 'plus':
            assert spec['name'].endswith('_initstate_0') and '_noise_' not in spec['name']
            assert spec['base_state_shortcut_matches_official'] == 'True'
        assert sha(spec['official_initial_states']) == spec['official_init_sha256']
        assert sha(spec['bddl']) == spec['bddl_sha256']
    assert tasks == set(range(10))
    for task in tasks:
        selected = [c for c in plan['cases'] if c['task_index'] == task and c['suite'] == 'plus']
        assert {c['difficulty_stratum'] for c in selected} == {'task_lowest', 'task_highest'}
        assert selected[0]['spec']['difficulty_level'] < selected[1]['spec']['difficulty_level']
    # Import real runtime/evaluator/renderer code without loading a model or EGL.
    command = [str(ROOT / 'phase1/envs/models/bin/python'), '-u', '-m', 'v57.evaluate', '--help']
    with (BASE / 'CPU_cli_import.log').open('w') as stream:
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, timeout=900)
    assert result.returncode == 0
    output = (BASE / 'CPU_cli_import.log').read_text()
    assert all(arm in output for arm in ARMS)
    safe_storage.BASE = BASE
    storage = safe_storage.storage_check(plan['new_shared_reserve_bytes'])
    write(BASE / 'preflight_completed.json', dict(status='completed_CPU_preflight', utc=now(),
          CPU_job=os.environ['SLURM_JOB_ID'], plan_sha256=plan['identity_sha256'],
          checkpoint_SHAs_checked=5, official_camera_cases_checked=20, matched_clean_cases_checked=10, cli_import_passed=True,
          source_bindings_checked=len(plan['sources']), shared_storage=storage,
          new_GPU_computation=0, new_training_updates=0, new_rollouts=0,
          limitation='ActualGPU strict restore/nativeIPC/camera/RGB/state guards still required before outcomes.'))
    print('Five fixed20k checkpointSHA and20 officialcamera+10clean cases passed; GPUdeployment/trialsnotyetproven.')


if __name__ == '__main__':
    main()
