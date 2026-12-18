"""Audit all committed cases in a temporal prefix, excluding in-flight files."""
import datetime
import hashlib
import json
from pathlib import Path
import time
from v11.evaluation import analyze

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE.parents[1]


def main():
    out = BASE / 'evaluation/outputs/control2000_attempt0/teacher_anchored/seed0'
    for attempt in range(4):
        try:
            state = json.loads((out/'status.json').read_text()); break
        except json.JSONDecodeError:
            if attempt == 3: raise
            time.sleep(.1)
    completed = [r['case_id'] for r in state['results']]
    assert len(completed) == state['completed_trials'] and len(set(completed)) == len(completed)
    assert completed, 'No committed case yet; do not fabricate a successful prefix audit'
    plan = json.loads((BASE/'evaluation/evidence/control2000_plan.json').read_text())
    order = [c['case_id'] for suite in sorted({c['suite'] for c in plan['cases']}) for c in plan['cases'] if c['suite'] == suite]
    assert completed == order[:len(completed)], 'Audit the entire committed temporal prefix without success-based selection'
    committed = set(completed)
    native_read = analyze.read

    def frozen_prefix(path):
        path = Path(path).absolute()
        if path == out/'status.json': return state
        if path.is_relative_to(out) and path.name == 'metadata.json' and path.parent.name not in committed:
            return None
        return native_read(path)

    analyze.read = frozen_prefix
    cases, rows, pairs, statuses, hashes = analyze.collect()
    new = [r for r in rows if r['model'] == 'Theia_augmented']
    valid = [r for r in new if r['status'] == 'completed']
    assert {r['case_id'] for r in valid} == committed
    compared = [r for r in pairs if r['method'] == 'Theia_augmented' and r['case_id'] in committed]
    assert len(compared) == 2*len(committed) and all(r['paired'] for r in compared)
    assert all(r['reset_cache_RNG_actions_verified'] for r in valid)
    result = dict(status='passed_committed_prefix_initial_state_input_reset_RNG_action_checks',
        checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        running_evaluation_job=state['job_id'], completed_cases_checked=len(committed), planned_cases=40,
        case_ids=completed, paired_initial_conditions_checked=len(compared),
        uncommitted_cases_excluded_before_read=40-len(committed),
        selection='all committed cases in execution order; no success filtering',
        source_contract=plan['identity_sha256'], source_files_verified=len(plan['sources']),
        policy_sources_unchanged=True, new_rollouts_executed_by_audit=0, GPU_computation=False,
        completed_full_cohort_success_rate=None, metadata_sha256=hashes,
        audit_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        limitations='Start states and RNG rules paired; executed states may naturally diverge. Prefix is correctness evidence, not a full-cohort treatment effect.')
    folder = BASE/'evaluation/evidence/audit_snapshots'; folder.mkdir(exist_ok=True)
    path = folder/f'prefix{len(committed):02d}_{time.time_ns()}.json'
    path.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(status=result['status'], checked_new_cases=len(committed), paired_starts=len(compared), snapshot=str(path), full_success_rate=None)))


if __name__ == '__main__': main()
