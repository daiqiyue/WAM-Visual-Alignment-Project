"""All fixed camera/clean pairs; no favorable-case filtering or tuning."""
import csv
import json
import statistics
import numpy as np
from .common import ROOT, BASE, ASSETS, ARMS, load_plan, now, sha, write
from .follow import accounting
from .evaluate import validate_result
from v34 import safe_storage


def main():
    plan = load_plan()
    jobs = json.loads((BASE / 'evaluation_jobs.json').read_text())
    assert len(jobs) == 15
    states = accounting(jobs)
    assert all(v['state'] == 'COMPLETED' and v['exit_code'] == '0:0' for v in states.values())
    rows, measurements, camera_config = [], {}, {}
    cases = {c['case_id']: c for c in plan['cases']}
    for arm in ARMS:
        model = dict(arm=arm, **plan['models'][arm])
        measurements[arm] = {}
        for shard in range(3):
            status = json.loads((BASE / 'evaluation' / arm / f'shard{shard}/status.json').read_text())
            assert status['status'] == 'completed' and status['completed_trials'] == 10
            assert {r['case_id'] for r in status['results']} == {c['case_id'] for c in plan['cases'][shard*10:(shard+1)*10]}
            assert status['inference_contract']['label_teacher_absent']
            for entry in status['results']:
                path = ROOT / entry['metadata']
                metadata = json.loads(path.read_text())
                case = cases[entry['case_id']]
                validate_result(path.parent, metadata, case, model, plan)
                assert metadata['v57_completed'] and metadata['checkpoint_sha256'] == model['sha256']
                assert metadata['protocol_sha256'] == plan['identity_sha256']
                assert str(metadata['job_id']) == str(jobs[arm + '_shard' + str(shard)])
                if case['suite'] == 'plus':
                    guard = json.loads((path.parent / 'camera_configuration_guard.json').read_text())
                    actual = {k: guard[k] for k in ['observed', 'agentview_position', 'agentview_quaternion']}
                    if arm == 'baseline':
                        camera_config[case['case_id']] = actual
                    assert actual == camera_config[case['case_id']]
                measurements[arm][case['case_id']] = bool(metadata['success'])
                rows.append(dict(arm=arm, case_id=case['case_id'], task_index=case['task_index'],
                    category=case['category'], stratum=case['difficulty_stratum'],
                    difficulty_level=case['spec'].get('difficulty_level'),
                    official_id=case['spec'].get('id'), variant=case['spec']['name'],
                    init_state_id=0, policy_seed=7, success=int(metadata['success']), steps=metadata['steps'],
                    checkpoint_sha256=model['sha256'], protocol_sha256=plan['identity_sha256'],
                    started_job_id=metadata['job_id'], metadata=str(path),
                    video=str(path.parent / 'simulator_rollout.mp4')))
        assert set(measurements[arm]) == set(cases)
    assert len(rows) == 150 and len({(r['arm'], r['case_id']) for r in rows}) == 150
    rates = []
    for arm in ARMS:
        for category in ['Clean', 'Camera Viewpoints']:
            selected = [r for r in rows if r['arm'] == arm and r['category'] == category]
            rates.append(dict(arm=arm, category=category, successes=sum(r['success'] for r in selected),
                              trials=len(selected), percent=100*statistics.mean(r['success'] for r in selected)))
    camera_ids = [c['case_id'] for c in plan['cases'] if c['suite'] == 'plus']
    paired = {}
    for reference in ['baseline', 'patch']:
        for arm in ARMS:
            if reference == arm:
                continue
            wins = [i for i in camera_ids if measurements[arm][i] and not measurements[reference][i]]
            losses = [i for i in camera_ids if not measurements[arm][i] and measurements[reference][i]]
            per_task = np.array([sum(int(measurements[arm][i]) - int(measurements[reference][i])
                                    for i in camera_ids if cases[i]['task_index'] == t)/2 for t in range(10)])
            # Fixed paired task cluster bootstrap, not training-seed uncertainty.
            draw = np.random.default_rng(570020).integers(0, 10, (10000, 10))
            interval = np.quantile(per_task[draw].mean(1)*100, [.025, .975]).tolist()
            paired[arm + '_vs_' + reference] = dict(wins=wins, losses=losses,
                net_successes=len(wins)-len(losses), effect_pp=float(per_task.mean()*100),
                exploratory_task_cluster_bootstrap95_pp=interval,
                caveat='One training seed,20camera cases; task bootstrap does not quantify seed uncertainty or prove universal benefit.')
    safe_storage.BASE = BASE
    storage = safe_storage.storage_check(5_000_000)
    output = ASSETS / 'results'
    output.mkdir(parents=True, exist_ok=False)
    (BASE / 'results').symlink_to(output, target_is_directory=True)
    for name, records in [('rollouts.csv', rows), ('success_rates.csv', rates)]:
        with (output / name).open('w') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader(); writer.writerows(records)
    value = dict(status='completed', utc=now(), plan_sha256=plan['identity_sha256'],
        new_rollouts=150, new_training_updates=0, rates=rates, all_camera_pairs=paired,
        scheduler=states, allocated_GPU_hours=sum(v['seconds'] for v in states.values())/3600,
        actual_storage=storage, scope=plan['scope'], no_human_review_claimed=True,
        clean_reference='10 new officialrow0 cases permodel. Physical initfiles SHA identical clean/Plus; compare methods within eachcase. Camera afterwarmup/running policy trajectories may differ.',
        interpretation='Newly exposed development subset, all cases retained. No tuning or checkpoint selection; not fullPlus or unseen final.')
    write(output / 'summary.json', value)
    write(BASE / 'evaluation_completion.json', dict(status='completed', utc=now(),
          valid_new_rollouts=150, summary_sha256=sha(output / 'summary.json')))


if __name__ == '__main__':
    main()
