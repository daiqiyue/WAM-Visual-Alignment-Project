"""Record task/perturbation mapping and analysis rules before new policy outcomes."""
import csv
import datetime
import json
from collections import Counter
from .common import ROOT, BASE, HERE, ORDER, source_gate, read, sha, digest


def main():
    training, evaluation = source_gate()
    target = HERE / 'plan.json'
    assert not target.exists()
    exposure_path = ROOT / 'alignment/v16/diagnostics/exposure_revision1/fixed_case_training_exposure.json'
    exposure = read(exposure_path)
    assert exposure['cases_sha256'] == training['evaluation_cases_sha256']
    prior = {r['case_id']: r for r in exposure['cases']}
    assert len(prior) == 40
    rows = []
    for case in training['evaluation_cases']:
        spec = case['spec']; old = prior[case['case_id']]
        assert (old['task_index'], old['base_task_name'], old['category']) == (case['task_index'], spec['base_task_name'], case['category'])
        name = spec.get('name', '')
        suffix = name[len(spec['base_task_name']) + 1:] if name else ''
        rows.append(dict(case_id=case['case_id'], task_index=case['task_index'], base_task_name=spec['base_task_name'],
                         suite=case['suite'], category=case['category'], Plus_id=spec.get('id'),
                         Plus_suite_index=spec.get('suite_index'), Plus_name=name, perturbation_suffix=suffix,
                         benchmark_difficulty_level=spec.get('difficulty_level'), optical_family=old['optical_family'],
                         optical_severity=old['optical_severity'], policy_seed=spec['policy_seed'],
                         requested_clean_init_state_id=spec.get('init_state_id'),
                         physical_start_proof='Saved initial_sim_state.npy; Plus defaults not fabricated as explicit protocol fields',
                         executions_per_model=1, new_training_seed=0, old_references_training_seed=0,
                         development_start_disjointness_from_training='unverified', formal_or_reserved=False))
    counts = Counter(r['category'] for r in rows)
    assert counts == Counter({'Clean': 10, 'Light Conditions': 10, 'Background Textures': 10, 'Sensor Noise': 10})
    assert all(sum(r['task_index'] == t for r in rows) == 4 for t in range(10))
    with (HERE / 'case_mapping.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    mapping = dict(cases=rows, category_counts=dict(counts), unique_task_init_groups=10,
                   repeated_policy_executions_not_independent_demonstrations=True, source_exposure=str(exposure_path))
    (HERE / 'case_mapping.json').write_text(json.dumps(mapping, indent=2) + '\n')
    sources = {str(p.relative_to(ROOT)): sha(p) for p in [*sorted(HERE.glob('*.py')), *sorted(HERE.glob('*.sbatch')),
               HERE / 'case_mapping.csv', HERE / 'case_mapping.json', HERE / 'revision_context.json', BASE / 'evaluation/source_plan.json', exposure_path]}
    value = dict(status='fixed_post_analysis_before_new_rollouts', created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                 training_plan_sha256=training['identity_sha256'], evaluation_source_sha256=evaluation['identity_sha256'], sources=sources,
                 model_order=ORDER, groups=['Clean', 'OOD', 'Light', 'Background', 'Sensor'],
                 expected_new_trials=80, expected_reused_trials=80, training_seed=0, task_init_groups=10,
                 display='Success percentages on fixed 0-100 axis; actual counts and all flips in CSV/report; no invented repeated C0 trials',
                 statistics='Reuse predeclared primary task-bootstrap contrasts; no new significance tests or result-driven subgroup selection',
                 subgroup_scope='Each task/category cell is one case, not an independently estimated task success probability',
                 outcome_filtering=False, video_selection='Link every case and every gain/loss; do not select only favorable clips',
                 execution='CPU only after primary80new+80reused audit completed; no policy run or training',
                 limits='Exposed subset, same ten scenes/starts, known optical families/severities; one training seed. v3 final and reserved140 unchanged.',
                 no_auto_training_or_reserved=True, goal_achieved=False)
    value['identity_sha256'] = digest(value)
    target.write_text(json.dumps(value, indent=2) + '\n')
    (HERE / 'jobs').mkdir(exist_ok=True)
    print(json.dumps({k: v for k, v in value.items() if k != 'sources'}, indent=2))


if __name__ == '__main__':
    main()
