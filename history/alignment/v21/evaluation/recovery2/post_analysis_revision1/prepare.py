"""CPU minimal reproduction of old-reference routing, all160 deterministic routes."""
import ast
import inspect
import json
import os
from pathlib import Path
import subprocess
from v21.common import ROOT, read, sha, digest
from v21.evaluation.recovery2.common import gate, HERE as RECOVERY

HERE = Path(__file__).resolve().parent


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('SLURM_JOB_ID')
    recovery = gate()
    result = read(RECOVERY / 'GPU_result.json')
    assert result['passed'] and all(r['first_input_exact'] and r['initial_physics_exact'] for r in result['cases'])
    log = (RECOVERY / 'jobs/report-6922207.log').read_text()
    assert 'audited_case' in log and "meta['v6_contract'] == expected" in log and 'AssertionError' in log
    overrides = {(s['mode'], s['case_id']) for s in recovery['slots']}
    cases = read(ROOT / 'alignment/v21/training_plan.json')['evaluation_cases']
    old = read(ROOT / 'alignment/v16/training_plan.json')['identity_sha256']
    new = recovery['training_plan_sha256']
    assert old != new
    routes = []
    for identity, name in [(old, 'old_v16'), (new, 'new_v21')]:
        for mode in ['native_official_aug', 'native_official_memory']:
            for case in cases:
                before = (mode, case['case_id']) in overrides
                after = before and identity == new
                routes.append(dict(source=name, mode=mode, case_id=case['case_id'], before=before, after=after))
    assert len(routes) == 160
    assert sum(r['before'] for r in routes if r['source'] == 'old_v16') == 2
    assert not any(r['after'] for r in routes if r['source'] == 'old_v16')
    assert sum(r['after'] for r in routes if r['source'] == 'new_v21') == 2
    assert all(r['before'] == r['after'] for r in routes if r['source'] == 'new_v21')
    from .report import adapt
    from v21.evaluation.recovery2 import report as native
    transformed = adapt(inspect.getsource(native.main))
    ast.parse(transformed)
    sources = {}
    for p in list(HERE.glob('*.py')) + list(HERE.glob('*.sbatch')) + [RECOVERY / 'report.py', RECOVERY / 'plan.json', RECOVERY / 'GPU_result.json', RECOVERY / 'jobs/report-6922207.log']:
        if p.suffix == '.py': ast.parse(p.read_text(), filename=str(p))
        if p.suffix == '.sbatch': subprocess.run(['bash', '-n', str(p)], check=True)
        sources[str(p.relative_to(ROOT))] = sha(p)
    plan = dict(state='CPU_only_router_training_identity_guard', recovery_plan_sha256=recovery['identity_sha256'],
        bug='Overlay keyed only by mode/case also intercepted old v16 rows; strict v6 contract check rejected before any result table',
        correction='Require selected training identity to equal original v21 identity before canonical overlay',
        change='One routing condition only; same160 cases, exact80 pairings, metrics/bootstrap/priority/cost rules unchanged',
        new_GPU_jobs=0, new_rollouts=0, sources=sources)
    plan['identity_sha256'] = digest(plan)
    with (HERE / 'plan.json').open('x') as f: f.write(json.dumps(plan, indent=2) + '\n')
    with (HERE / 'routing_reproduction.json').open('x') as f: f.write(json.dumps(routes, indent=2) + '\n')
    proof = dict(passed=True, CPU_job=os.environ['SLURM_JOB_ID'], plan_sha256=plan['identity_sha256'],
        deterministic_routes=160, wrong_old_routes_before=2, wrong_old_routes_after=0,
        same_new_routes_after=80, exact_new_overrides=2,
        transformed_main_parses=True, new_GPU_jobs=0, new_rollouts=0)
    with (HERE / 'CPU_qualification.json').open('x') as f: f.write(json.dumps(proof, indent=2) + '\n')
    print(json.dumps(proof, indent=2))


if __name__ == '__main__': main()
