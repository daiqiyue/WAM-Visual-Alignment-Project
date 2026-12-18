"""Execution-only amendment: preserve the frozen training driver and losses."""
import json
import os
from pathlib import Path
import sys
import traceback

from v33.common import ROOT, digest, now, sha, write
from v107_action_key_main.common import ASSETS, BASE, plan
from .masked_diagnostic import update as guarded_update

HERE = Path(__file__).parent
MANIFEST = HERE / 'masked_execution_plan.json'


def checked_amendment():
    original = plan()
    amendment = json.loads(MANIFEST.read_text())
    assert amendment['identity_sha256'] == digest({k: v for k, v in amendment.items() if k != 'identity_sha256'})
    assert amendment['science_plan_sha256'] == original['identity_sha256']
    for name, expected in amendment['sources'].items():
        assert sha(ROOT / name) == expected, name
    proof = json.loads((HERE / 'masked_diagnostic_review/CPU_result.json').read_text())
    assert proof['status'] == 'passed_real_update_masked_diagnostic_CPU_reproducer'
    assert proof['tests'] == 4 and proof['failures'] == proof['errors'] == 0
    for name, expected in proof['sources'].items():
        assert sha(ROOT / name) == expected, name
    disposition = json.loads((HERE / 'masked_diagnostic_review/original_disposition.json').read_text())
    assert disposition['status'] == 'original_teacher_jobs_terminal_preserved_before_first_milestone'
    assert {v['arm'] for v in disposition['jobs']} == {'current', 'future'}
    assert all(v['last_logged_total_step'] < 5000 and not v['milestone_checkpoints'] for v in disposition['jobs'])
    return amendment


def add_provenance(value, amendment):
    if not isinstance(value, dict) or value.get('status') not in (
        'completed_action_key20000_GPU_pending_CPU', 'resource_yielded_full_resume_not_completed'
    ):
        return value
    return dict(value, execution_amendment=dict(
        path=str(MANIFEST), sha256=sha(MANIFEST), identity_sha256=amendment['identity_sha256'],
        reason='Do not require a nonzero auxiliary gradient for an entirely masked near-future target',
        unchanged_policy_loss_mask_optimizer_and_budget=True,
        abandoned_original_jobs=amendment['abandoned_original_jobs']))


def main():
    amendment = checked_amendment()
    from v107_action_key_main import train as driver
    from v98_native_relation_qualification.runtime import update as original_update
    assert driver.update is original_update, 'Refuse an unreviewed nested update replacement'
    arm = sys.argv[sys.argv.index('--arm') + 1]
    assert arm in ['current', 'future']
    job = os.environ['SLURM_JOB_ID']
    out = ASSETS / arm / ('GPU_' + job)
    original_write = driver.write
    receipt = dict(utc=now(), status='diagnostic_execution_amendment_admitted', arm=arm, GPU_job=job,
                   manifest=str(MANIFEST), manifest_sha256=sha(MANIFEST),
                   science_plan_sha256=amendment['science_plan_sha256'])
    write(HERE / f'execution_{job}.json', receipt)

    def recorded_write(path, value):
        if out.is_dir() and not (out / 'execution_amendment.json').exists():
            original_write(out / 'execution_amendment.json', dict(receipt, manifest_content=amendment))
        return original_write(path, add_provenance(value, amendment))

    driver.update = guarded_update
    driver.write = recorded_write
    try:
        driver.main()
        checked_amendment()
        write(HERE / f'execution_{job}_returned.json', dict(receipt, status='original_driver_returned_check_model_status_separately'))
    except Exception:
        original_write(BASE / f'failed_{job}.json', dict(status='failed', error=traceback.format_exc(),
                       new_rollouts=0, not_a_completed_model=True, execution_amendment=receipt))
        raise
    finally:
        driver.update = original_update
        driver.write = original_write


if __name__ == '__main__':
    main()
