import ast
import datetime
import json
import os
import subprocess
from .common import HERE, BASE, ROOT, EV, read, sha, digest, training_gate


def main():
    assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and os.environ['SLURM_JOB_ID']
    training, old = training_gate()
    previous = ROOT / 'alignment/v26/evaluation/revision2/evidence'
    prior_plan = read(previous / 'source_plan.json'); prior_proof = read(previous / 'CPU_preflight.json')
    assert prior_proof['passed'] and prior_proof['source_plan_sha256'] == prior_plan['identity_sha256']
    assert prior_plan['cases_sha256'] == old['evaluation_cases_sha256']
    refs = previous / 'references.json'
    assert sha(refs) == prior_plan['sources'][str(refs.relative_to(ROOT))]
    records = read(refs)
    assert len(records['records']) == 80 and len(records['canonical_starts']) == 40
    assert {r['case_id'] for r in records['records']} == {c['case_id'] for c in old['evaluation_cases']}
    for record in records['records']:
        assert sha(record['metadata']) == record['metadata_sha256']
    assert not (EV / 'references.json').exists()
    (EV / 'references.json').write_bytes(refs.read_bytes())
    sources = dict(training['sources'])
    for name, expected in prior_plan['sources'].items():
        assert sha(ROOT / name) == expected, name
        assert name not in sources or sources[name] == expected
        sources[name] = expected
    for path in list(HERE.glob('*.py')) + list(HERE.glob('*.sbatch')) + [EV / 'references.json',
        BASE / 'evidence/training_plan.json', previous / 'CPU_preflight.json', previous / 'source_plan.json',
        ROOT / 'alignment/v29/evaluation/evidence/by_case.csv', ROOT / 'alignment/v29/evaluation/evidence/summary.json']:
        if path.suffix == '.py':ast.parse(path.read_text())
        if path.suffix == '.sbatch':subprocess.run(['bash','-n',str(path)],check=True)
        sources[str(path.relative_to(ROOT))] = sha(path)
    rule = training['replication_priority']
    plan = dict(state='locked_before_any_new_v30_control', created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        CPU_source_job=os.environ['SLURM_JOB_ID'], training_plan_sha256=training['identity_sha256'],
        cases_sha256=old['evaluation_cases_sha256'], shards=prior_plan['shards'],
        new_rollouts=40, reused_reference_rollouts=80, fixed_updates=5000,
        settings=['background_aug','uniform_memory','sampled_visual_gradient_route'],
        selection='All original40 exposed cases, fixed5000; no selection using new outcomes',
        comparison_priority=dict(vs_new_aug=rule, vs_new_uniform_Memory=rule),
        primary_comparison_key='vs_new_aug', secondary='Uniform Memory descriptive; not the primary expansion rule',
        task_bootstrap=prior_plan['task_bootstrap'],
        reference_audit_reused_from=str(previous / 'CPU_preflight.json'),
        reference_audit_reused_sha256=sha(previous / 'CPU_preflight.json'),
        inference='Unchanged original native actor/normalization/RNG/renderer/replan520; no auxiliary sampler or external teacher online',
        retry='Preserve all real520 failures. No policy-failure retries; infrastructure errors separate.',
        formal_or_reserved=False, goal_achieved=False, sources=sources)
    plan['identity_sha256'] = digest(plan)
    with (EV / 'source_plan.json').open('x') as f:json.dump(plan,f,indent=2)
    print({k:v for k,v in plan.items() if k!='sources'},flush=True)


if __name__ == '__main__':
    main()
