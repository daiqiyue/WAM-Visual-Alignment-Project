"""Freeze reference routes and full40 execution contract before new outcomes."""
import ast
import csv
import datetime
import json
import subprocess
from .common import ROOT, BASE, HERE, gate, read, sha, digest, checked


def main():
    assert not (HERE / 'source_plan.json').exists() and not (HERE / 'references.json').exists()
    training, old = gate()
    scope = checked(BASE / 'full/scope.json')
    parent = checked(ROOT / 'alignment/v21/evaluation/source_plan.json')
    summary = read(ROOT / 'alignment/v21/evaluation/summary.json')
    assert summary['new_valid_trials'] == summary['reused_valid_trials'] == 80
    raw = list(csv.DictReader((ROOT / 'alignment/v21/evaluation/by_case.csv').open()))
    mapping = {'new_aug':'background_aug', 'new_memory':'uniform_memory'}
    records, canonical = [], {}
    sources = dict(training['sources'])
    for name, expected in parent['sources'].items():
        assert name not in sources or sources[name] == expected, name
        sources[name] = expected
    for row in raw:
        if row['setting'] not in mapping: continue
        metadata = __import__('pathlib').Path(row['metadata'])
        assert sha(metadata) == summary['metadata_sha256'][str(metadata)]
        dest = metadata.parent
        record = dict(setting=mapping[row['setting']], parent_setting=row['setting'], case_id=row['case_id'],
            metadata=str(metadata), metadata_sha256=sha(metadata), mode=read(metadata)['mode'])
        records.append(record)
        start = dict(first_input=read(dest / 'first_input.json'), initial_state=str(dest / 'initial_sim_state.npy'),
                     metadata=str(metadata))
        if row['case_id'] in canonical:
            assert canonical[row['case_id']]['first_input'] == start['first_input']
        else: canonical[row['case_id']] = start
        for name in ['metadata.json','first_input.json','initial_sim_state.npy','reset.json','action_trace.jsonl','actions.npy']:
            path = dest / name
            sources[str(path.relative_to(ROOT))] = sha(path)
    assert len(records) == 80 and len(canonical) == 40
    # Supplemental diagnostic reference is immutable v22, never a new rollout.
    v22_summary=read(ROOT/'alignment/v22/evaluation/summary.json')
    v22_rows=list(csv.DictReader((ROOT/'alignment/v22/evaluation/by_case.csv').open()))
    v22_records=[]
    for row in v22_rows:
        if row['setting']!='weighted_memory':continue
        metadata=__import__('pathlib').Path(row['metadata'])
        assert sha(metadata)==v22_summary['metadata_sha256'][str(metadata)]
        assert read(metadata.parent/'canonical_start_guard.json')['passed']
        v22_records.append(dict(case_id=row['case_id'],metadata=str(metadata),metadata_sha256=sha(metadata)))
        for name in ['metadata.json','first_input.json','initial_sim_state.npy','reset.json','action_trace.jsonl','actions.npy','canonical_start_guard.json']:
            path=metadata.parent/name;sources[str(path.relative_to(ROOT))]=sha(path)
    assert len(v22_records)==40
    refs = dict(parent_training_plan_sha256=old['identity_sha256'], records=records, canonical_starts=canonical,
                diagnostic_v22_records=v22_records,
                route='Actual v21 by_case.csv metadata paths, including two R2 corrected canonical starts; no mode-only overlay',
                old_results_read_only=True)
    with (HERE / 'references.json').open('x') as stream: stream.write(json.dumps(refs, indent=2) + '\n')
    paths = list(HERE.glob('*.py')) + list(HERE.glob('*.sbatch'))
    paths += [HERE / 'references.json', BASE / 'plan.json', BASE / 'full/scope.json',
        ROOT / 'alignment/v21/evaluation/by_case.csv', ROOT / 'alignment/v21/evaluation/summary.json',
        ROOT / 'alignment/v21/evaluation/recovery2/post_analysis_revision1/completed_analysis.json',
        ROOT / 'alignment/v21/evaluation/binding.json', ROOT / 'alignment/v21/evaluation/source_plan.json']
    paths += [ROOT/'alignment/v22/evaluation'/s for s in ['summary.json','by_case.csv','binding.json','source_plan.json']]
    for path in paths:
        if path.suffix == '.py': ast.parse(path.read_text(), filename=str(path))
        if path.suffix == '.sbatch': subprocess.run(['bash','-n',str(path)],check=True)
        sources[str(path.relative_to(ROOT))] = sha(path)
    assert all(sha(ROOT/name) == expected for name, expected in sources.items())
    plan = dict(state='locked_before_any_new_v23_control', created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        training_plan_sha256=training['identity_sha256'], full_scope_sha256=scope['identity_sha256'],
        cases_sha256=old['evaluation_cases_sha256'], shards=parent['shards'], new_rollouts=40, reused_reference_rollouts=80,
        fixed_updates=5000, settings=['background_aug','uniform_memory','balanced_memory'],
        supplemental_diagnostic_v22_readonly_rollouts=40,
        selection='All original40 exposed cases, fixed5000; no checkpoint or case selection using outcomes',
        comparison_priority=scope['comparison_priority'], task_bootstrap=parent['task_bootstrap'],
        start_guard='Before action0, exact canonical RGB/proprio/instruction/physical state; mismatch infrastructure-invalid regardless of reward',
        inference='Original native actor/RNG/renderer/replan/520 horizon, no training-only gradient weights',
        retry='No policy-failure retry. Preserve infrastructure-invalid attempts; any recovery requires separate frozen protocol.',
        resource='Four one-H100 shards on currently qualified healthy node; real account/QOS constraints, no GPU-hour soft cap',
        formal_or_reserved=False, goal_achieved=False, sources=sources)
    plan['identity_sha256'] = digest(plan)
    with (HERE / 'source_plan.json').open('x') as stream: stream.write(json.dumps(plan, indent=2) + '\n')
    print(json.dumps({k:v for k,v in plan.items() if k!='sources'},indent=2))


if __name__ == '__main__': main()
