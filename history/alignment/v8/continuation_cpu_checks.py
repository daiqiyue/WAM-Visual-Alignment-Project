"""Stdlib-only resource/selection guard checks; never imports GPU runtimes."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch


def main():
    base = Path(__file__).resolve().parent
    path = base / 'continue_adequacy.py'
    spec = importlib.util.spec_from_file_location('continuation_guard_under_test', path)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    assert not runner.PLAN.exists(), 'These pre-selection checks must precede choosing a run'
    for phase in ['smoke', 'full']:
        try:
            runner.gate(phase)
        except AssertionError as error:
            assert 'No selected continuation plan' in str(error)
        else:
            raise AssertionError('Missing experiment decision was admitted')
    assert 'torch' not in sys.modules
    assert runner.wall_seconds('00:10:00') == 600
    assert runner.wall_seconds('03:15:00') == 11700
    assert runner.wall_seconds('1-00:00:00') == 86400
    cases = [
        ('allocated_single_GPU', '00:10:00', 'compute-test', '1', True),
        ('excessive_walltime', '00:15:00', 'compute-test', '1', False),
        ('login_node_even_with_job_ID', '00:10:00', 'login-test', '1', False),
        ('two_GPUs_exceed_budget_assumption', '00:10:00', 'compute-test', '2', False),
    ]
    outcomes = []
    for name, limit, actual_host, GPUs, admit in cases:
        response = type('Reply', (), {'stdout': f'TimeLimit={limit} NodeList=compute-test '
                        f'UserId=test({os.getuid()}) AllocTRES=cpu=8,gres/gpu={GPUs}'})()
        with patch.dict(os.environ, {'SLURM_JOB_ID': '12345'}), \
             patch.object(runner.socket, 'gethostname', return_value=actual_host), \
             patch.object(runner.subprocess, 'run', return_value=response):
            passed = True
            try:
                runner.check_allocation({'GPU_caps_seconds': {'smoke': 600}}, 'smoke')
            except AssertionError:
                passed = False
            assert passed == admit, name
        outcomes.append(dict(case=name, expected_admitted=admit, actual_admitted=passed))
    plan = json.loads((base / 'evidence/control2000_plan.json').read_text())
    root = base.parents[1]
    changed = [p for p, value in plan['sources'].items() if hashlib.sha256((root / p).read_bytes()).hexdigest() != value]
    assert not changed
    result = dict(status='passed_CPU_guard_only', syntax='Python executed; sbatch separately syntax-checked',
                  missing_selection_plan_rejected_before_torch_import_both_phases=True,
                  mocked_resource_checks=outcomes, frozen_current_source_count=len(plan['sources']),
                  changed_current_sources=changed,
                  sources={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                           [path, Path(__file__), base / 'continue_adequacy.sbatch']},
                  GPU_execution='not_run', new_GPU_jobs=0,
                  training_selection='not_decided_current_evaluation_incomplete')
    (base / 'evidence/continuation_runner_CPU_guard.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
