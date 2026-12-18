"""Aggregate all ten fixed isolated-process render diagnostics on CPU."""
import json
import os
from pathlib import Path
from .cache import BASE, ROOT, sha, digest


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    plan=json.loads((BASE/'evidence/environment_pairs_isolated2_plan.json').read_text())
    assert digest({k:v for k,v in plan.items() if k!='identity_sha256'})==plan['identity_sha256']
    for name,expected in plan['sources'].items():assert sha(ROOT/name)==expected,name
    target=BASE/'evidence/environment_pairs_isolated2_retry_summary.json';assert not target.exists()
    results=[];missing=[]
    for task_id in range(10):
        path=BASE/f'evidence/environment_pairs_isolated2/task{task_id:02d}_result.json'
        if not path.exists():missing.append(task_id);continue
        d=json.loads(path.read_text());assert d['plan_sha256']==plan['identity_sha256']
        assert all(row['task_id']==task_id for row in d['rows'])
        results.append(d)
    rows=[r for d in results for r in d['rows']]
    assert len({(r['task_id'],r['frame']) for r in rows})==len(rows)
    passed=len(results)==10 and len(rows)==30 and all(d.get('fixed_contract_pass',False) for d in results)
    fields=['exact_condition_physics','exact_other_visual_fields','exact_proprio','exact_restore_state','exact_restore_RGB']
    summary=dict(status='completed_isolated_backend_measurement' if len(results)==10 else 'incomplete_isolated_backend_measurement',
                 CPU_job=os.environ.get('SLURM_JOB_ID'),plan_sha256=plan['identity_sha256'],fixed_backend_contract_pass=passed,
                 tasks_measured=len(results),states_measured=len(rows),missing_tasks=missing,pass_counts={k:sum(r[k] for r in rows) for k in fields},
                 raw_canonical_max_abs_drift=max((r['raw_canonical_max_abs_drift'] for r in rows),default=None),
                 manual_native_proprio_max_abs=max((r['manual_native_quaternion_proprio_max_abs'] for r in rows),default=None),
                 outside_texture_RGB_byte_changes=sum(r['outside_texture_RGB_byte_changes'] for r in rows),
                 GPU_jobs=[d['job_id'] for d in results],asset_dir=plan['asset_dir'],rows=rows,
                 new_training_updates=0,new_rollouts=0,full_training_cache_verified=False,
                 original_LeRobot_RGB_or_proprio_join_verified=False,
                 interpretation='This tests independent-process backend correctness, not policy benefit or original dataset correspondence. Per-window labels/masks and full cache must still pass before training.')
    target.write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='rows'},indent=2))
    if not passed:raise SystemExit(2)


if __name__=='__main__':main()
