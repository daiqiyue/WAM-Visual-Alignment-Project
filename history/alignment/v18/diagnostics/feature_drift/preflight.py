"""Validate reused metric code and fixed checkpoint/window list on CPU."""
import ast
import datetime
import json
import os
from .launch import ROOT, HERE, gate, read


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('SLURM_JOB_ID')
    plan = gate(); target = HERE / 'CPU_preflight.json'; assert not target.exists()
    old = ast.parse((ROOT / 'alignment/v17/diagnostics/feature_drift/measure.py').read_text())
    new = ast.parse((HERE / 'measure.py').read_text())
    for name in ['region', 'metrics']:
        a = next(n for n in old.body if isinstance(n, ast.FunctionDef) and n.name == name)
        b = next(n for n in new.body if isinstance(n, ast.FunctionDef) and n.name == name)
        assert ast.dump(a, include_attributes=False) == ast.dump(b, include_attributes=False)
    keys = list(plan['validation_samples'].values()); assert len(set(keys)) == len(keys) == 20
    for model in plan['models']:
        assert [s['step'] for s in model['states']] == [0, 5000]
        for state in model['states']:
            reference = read(state['validation'])
            assert [r['sample'] for r in reference['samples']] == keys
            assert reference['windows'] == 20 and reference['episodes'] == 10
    result = dict(passed=True, CPU_job=os.environ['SLURM_JOB_ID'], checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  plan_sha256=plan['identity_sha256'], region_and_metric_AST_exact_to_completed_v17=True,
                  models=2, states_per_model=2, validation_windows=20, validation_episodes=10,
                  expected_existing_memory_scalar_checks=160, expected_scalar_rows=9600,
                  new_training=0, new_rollouts=0)
    target.write_text(json.dumps(result, indent=2) + '\n'); print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
