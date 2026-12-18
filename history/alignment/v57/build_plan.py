"""Select camera cases from metadata only, before any new policy outcomes."""
import csv
import json
from pathlib import Path
from .common import ROOT, BASE, ARMS, digest, now, sha, write
from v34.submit_ready import EXCLUDED


def main():
    assert not (BASE / 'evaluation_plan.json').exists()
    source = ROOT / 'alignment/evaluation_reservation_20261115/reservation_manifest_reconciled.json'
    inventory = json.loads(source.read_text())
    old = json.loads((ROOT / 'alignment/v34/training_plan.json').read_text())
    models = json.loads((ROOT / 'alignment/v34/evaluation_models.json').read_text())['models']
    cases = []
    for task in range(10):
        current = next(c for c in inventory['clean_cases'] if c['base_task_index'] == task and c['init_state_id'] == 0)
        name = current['base_task_name']
        state = ROOT / 'phase1/vendor/LIBERO/libero/libero/init_files/libero_10' / (name + '.pruned_init')
        bddl = ROOT / 'phase1/vendor/LIBERO/libero/libero/bddl_files/libero_10' / (name + '.bddl')
        assert sha(state) == current['official_init_sha256']
        spec = dict(current, category='Clean', name=name, official_initial_states=str(state),
                    bddl=str(bddl), bddl_sha256=sha(bddl))
        cases.append(dict(case_id=current['case_id'], suite='clean', task_index=task,
                          category='Clean', difficulty_stratum='clean_reference', spec=spec))
    for task in range(10):
        candidates = [c for c in inventory['plus_cases'] if c['category'] == 'Camera Viewpoints' and c['base_task_index'] == task]
        levels = sorted({c['difficulty_level'] for c in candidates})
        assert len(levels) > 1
        for label, level in [('task_lowest', levels[0]), ('task_highest', levels[-1])]:
            chosen = min((c for c in candidates if c['difficulty_level'] == level),
                         key=lambda c: digest(['v57_camera_development_20261116', task, label, c['name']]))
            assert chosen['base_state_shortcut_matches_official'] == 'True'
            assert chosen['name'].endswith('_initstate_0')
            angles = chosen['name'].split('_view_')[1].split('_initstate_')[0].split('_')
            assert len(angles) == 5
            parameters = dict(zip(['horizon_view', 'vertical_view', 'scale_factor', 'end_point_rot', 'end_point_vertical'],
                                  [float(angles[0]), float(angles[1]), int(angles[2])/100, float(angles[3]), float(angles[4])]))
            spec = dict(chosen, id=chosen['official_id'], camera_parameters=parameters)
            cases.append(dict(case_id=chosen['case_id'], suite='plus', task_index=task,
                              category='Camera Viewpoints', difficulty_stratum=label, spec=spec))
    assert len(cases) == 30 and len({c['case_id'] for c in cases}) == 30
    # Existing source contracts plus exact new runtime/evaluator/vendor paths.
    sources = dict(old['sources'])
    paths = [source, ROOT / 'alignment/v34/training_plan.json', ROOT / 'alignment/v34/evaluation_models.json',
             ROOT / 'alignment/v6/storage.json', ROOT / 'alignment/configs/C0.json']
    for directory in ['v3', 'v6', 'v7', 'v10', 'v33', 'v34', 'v57']:
        paths += list((ROOT / 'alignment' / directory).glob('*.py'))
    paths += list(BASE.glob('*.sbatch'))
    paths += list((ROOT / 'alignment/vendor/LIBERO-plus/libero/libero/envs/problems').glob('*.py'))
    paths += [ROOT / 'alignment/vendor/LIBERO-plus/libero/libero/envs/env_wrapper.py']
    for case in cases:
        paths += [Path(case['spec']['bddl']), Path(case['spec']['official_initial_states'])]
    for path in paths:
        sources[str(path.relative_to(ROOT))] = sha(path)
    value = dict(created_utc=now(), hypothesis='Cross-view alignment has not been directly tested under camera viewpoint shifts; test all three methods and both matched controls without further training.',
        selection='Per task select lowest and highest available official camera difficulty; within each stratum choose minimum fixed salted SHA of name. No success/action/video inspection used. Ten new clean references use the same officialrow0 physical initfiles.',
        inventory_source=str(source.relative_to(ROOT)), inventory_sha256=sha(source),
        models={arm: models[arm] for arm in ARMS}, cases=cases, case_list_sha256=digest(cases),
        original_training_plan_sha256=old['identity_sha256'], sources=sources,
        new_training_updates=0, new_teacher_encoding=0, max_new_rollouts=150,
        camera_trials_per_model=20, clean_trials_per_model=10, shards_per_model=3,
        policy_seed=7, sampling='unchanged native4Euler/replan8/8x7; counter/cache/RNG reset everytrial; paired starts across methods, naturally diverging policy trajectories',
        excluded_GPU_nodes=EXCLUDED, shared_storage_cap_bytes=400000000000, new_shared_reserve_bytes=1500000000,
        previous_conditional_pipeline_forecast_bytes=388682328983,
        conditional_forecast_with_this_study_bytes=390182328983,
        capacity_caveat='Conditional estimate, not measured peak; no unknown writes included. WholeShared guard before save/trial; retain all old files.',
        scope='One trainingseed; newly exposed20camera development cases/10matchedclean permodel; not fullLIBEROPlus, not v3final or unseen final.',
        final_candidate_inventory='Original reservation was an unexecuted candidate inventory, not locked final. Preserve it; these20variant IDs are now explicitly development exposure and must be excluded by any later final selection.',
        admission='Baselineall30cases must pass infrastructure; policy failures retained and never affect admission of otherarms. No automatic GPU retries.',
        results_policy='All150outcomes/all paired wins/losses reported; actual20k checkpoints fixed; no tuning/selection on these outcomes.')
    value['identity_sha256'] = digest(value)
    write(BASE / 'evaluation_plan.json', value)
    with (BASE / 'case_selection.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=['case_id', 'task_index', 'category', 'stratum', 'difficulty', 'official_id', 'variant'])
        writer.writeheader()
        writer.writerows(dict(case_id=c['case_id'], task_index=c['task_index'], category=c['category'],
            stratum=c['difficulty_stratum'], difficulty=c['spec'].get('difficulty_level'),
            official_id=c['spec'].get('id'), variant=c['spec']['name']) for c in cases)
    write(BASE / 'development_exposure_addendum.json', dict(utc=now(), plan_sha256=value['identity_sha256'],
          inventory_preserved=True, treatment='newlydeclareddevelopment_not_final',
          variants=[c['spec']['name'] for c in cases if c['suite']=='plus'],
          official_ids=[c['spec']['id'] for c in cases if c['suite']=='plus']))
    print(json.dumps(dict(plan_sha256=value['identity_sha256'], sources=len(sources), cases=30, max_new_rollouts=150)))


if __name__ == '__main__':
    main()
