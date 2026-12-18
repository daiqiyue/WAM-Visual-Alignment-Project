import csv
import datetime
from pathlib import Path

import numpy as np

from .common import HERE, ROOT, SETTINGS, digest, read, sha, write_new


def main():
    prior = ROOT / 'alignment/v27/evaluation/evidence'
    summary = read(prior / 'summary.json')
    assert summary['new_valid_trials'] == summary['reused_valid_trials'] == 80
    assert summary['valid_infrastructure_errors'] == 0
    protocol_path = ROOT / 'alignment/v21/training_plan.json'
    protocol = read(protocol_path)
    definitions = {c['case_id']: c for c in protocol['evaluation_cases']}
    with (prior / 'by_case.csv').open() as f:
        rows = list(csv.DictReader(f))
    selected = [r for r in rows if int(r['task_index']) in [6, 7, 9] and r['category'] in ['Clean', 'Background Textures']]
    assert len(selected) == 24 and len({r['case_id'] for r in selected}) == 6
    sources = {}

    def bind(path):
        path = Path(path)
        sources[str(path.relative_to(ROOT))] = sha(path)

    for p in [prior / 'summary.json', prior / 'by_case.csv', protocol_path,
              ROOT / 'alignment/v27/evidence/completion_decision.json']:
        bind(p)
    bind(ROOT / 'alignment/v28/evidence/attempt0_failure.json')
    for p in list(HERE.glob('*.py')) + list(HERE.glob('*.sbatch')):
        bind(p)
    for p in [ROOT / 'phase1/scripts/run_diagnostic.py', ROOT / 'alignment/scripts/evaluate_plus.py',
              ROOT / 'alignment/v24/replay_clean_qualification6/full_data.py']:
        bind(p)
    cases = []
    for row in sorted(selected, key=lambda r: (r['setting'], r['case_id'])):
        original = definitions[row['case_id']]
        assert original['suite'] == row['suite'] and original['task_index'] == int(row['task_index'])
        source = Path(row['metadata']).parent
        spec = original['spec']
        vendor = ROOT / ('phase1/vendor/LIBERO' if row['suite'] == 'clean' else 'alignment/vendor/LIBERO-plus')
        resource = vendor / 'libero/libero'
        bddl_name = row['base_task_name'] if row['suite'] == 'clean' else spec['name']
        bddl = resource / 'bddl_files/libero_10' / (bddl_name + '.bddl')
        initial = resource / 'init_files/libero_10' / (row['base_task_name'] + '.pruned_init')
        for p in [bddl, initial, resource / 'envs/env_wrapper.py', resource / 'envs/bddl_base_domain.py']:
            bind(p)
        for name in ['actions.npy', 'metadata.json', 'initial_sim_state.npy', 'first_input.json', 'reset.json', 'action_trace.jsonl']:
            bind(source / name)
        actions = np.load(source / 'actions.npy', allow_pickle=False)
        assert actions.shape == (int(row['steps']), 7) and np.isfinite(actions).all()
        assert np.isin(actions[:, 6], [-1., 1.]).all()
        case = dict(id=row['setting'] + '.' + row['case_id'], setting=row['setting'], case_id=row['case_id'],
                    suite=row['suite'], task_index=int(row['task_index']), category=row['category'],
                    source=str(source), vendor=str(vendor), bddl=str(bddl), initial_file=str(initial),
                    init_state_id=spec.get('init_state_id', 0), steps=int(row['steps']),
                    success=row['success'] == 'True', checkpoint_sha256=row['checkpoint_sha256'], reference=None)
        if row['setting'] == 'old_memory' and row['suite'] != 'clean':
            ref = ROOT / 'alignment/v24/visited_state_intervention1/outputs/uniform_memory' / f'task{case["task_index"]:02d}/native'
            proof = read(ref / 'result.json')
            assert proof['all_historical_raw_suffix_chunks_and_all_executed_commands_exact']
            assert proof['case_id'] == row['case_id'] and sha(ref / 'arrays.npz') == proof['arrays_sha256']
            with np.load(ref / 'arrays.npz', allow_pickle=False) as f:
                assert np.array_equal(f['actions'], actions)
                assert np.array_equal(f['states'][0], np.load(source / 'initial_sim_state.npy', allow_pickle=False))
                assert len(f['states']) == len(actions) + 1
            bind(ref / 'arrays.npz'); bind(ref / 'result.json')
            case['reference'] = str(ref / 'arrays.npz')
        cases.append(case)
    fixture_ids = ['old_memory.plus_case019', 'old_memory.plus_case028', 'old_memory.clean_case006']
    assert all(x in {c['id'] for c in cases} for x in fixture_ids)
    plan = dict(preserved_failed_attempt=str(ROOT / 'alignment/v28/evidence/attempt0_failure.json'), correction='Existing ImageMagick search paths restored; physics and metrics unchanged', state='locked_CPU_diagnostic_not_policy_evaluation', created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        role='Post-hoc failure diagnosis on existing exposed development commands; not new success-rate evidence',
        previous_turn='progress_v27_two5000_native80_two142_all40_AI_and_CPU_actions_completed',
        previous_completion_sha256=sha(ROOT / 'alignment/v27/evidence/completion_decision.json'),
        tasks=[6, 7, 9], selection='All four locked policies, three persistent background cases and their matching clean cases. No success-selected examples.',
        cases=cases, qualification=fixture_ids, planned_saved_command_replays=24, qualification_reused_in_main=True,
        exact_requirements=['Initial flattened state bitwise equal', 'Initial proprio hash exact',
            'All521 reference states bitwise equal for each applicable historical failed background trajectory',
            'Recorded first success/termination step and outcome exact', 'Metrics leave all checked cached physical fields and RNG unchanged'],
        simulation=dict(camera_observations=False, offscreen_renderer=False, renderer=False, seed=7, warmup_actions=10,
                        already_converted_gripper_commands=True, no_second_gripper_mapping=True, no_policy_loaded=True),
        metrics=['Every original BDDL goal predicate at each step', 'Object both-fingerpad contact proxy',
                 'EEF distance to object body origin (meters)', 'Object body origin z relative to initial (meters)', 'Gripper qpos'],
        limitations=['Grasp proxy is both fingerpad contact, not semantic grasp correctness.',
            'Body origin distance and lift are descriptive proxies, not task goals.',
            'Initial/terminal checks cannot establish all original intermediate states where no reference exists.',
            'Replay is not a new independent policy trial; no updated success rates or training from it.'],
        new_policy_calls=0, new_policy_rollouts=0, new_training_updates=0, new_GPU_jobs=0,
        teachers_changed=False, action_architecture_changed=False, formal_or_reserved=False,
        sources=sources, goal_achieved=False)
    plan['identity_sha256'] = digest(plan)
    write_new(HERE / 'evidence/plan.json', plan)
    print(dict(state=plan['state'], cases=len(cases), qualification=fixture_ids, plan_sha256=plan['identity_sha256']))


if __name__ == '__main__':
    main()
