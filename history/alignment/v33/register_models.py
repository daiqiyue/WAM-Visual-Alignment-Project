"""Register completed, fixed-endpoint models before their evaluation."""
import json
from .common import BASE, load_plan, sha, write, now


def main():
    plan = load_plan()
    path = BASE / 'evaluation_models.json'
    lock = json.loads(path.read_text())
    assert lock['plan_sha256'] == plan['identity_sha256']
    for method, attempt in [('relation', 0), ('cross_view', 1), ('temporal_stage', 0)]:
        directory = BASE / 'outputs' / f'{method}_full_attempt{attempt}' / 'warm_theia/seed0'
        status_path = directory / 'status.json'
        if not status_path.exists():
            continue
        status = json.loads(status_path.read_text())
        if status['status'] != 'completed':
            continue
        assert status['updates_completed'] == 2000
        assert status['resume_test']['passed'] and status['inference_test']['exact_repeat']
        assert json.loads((directory / 'all_loss_restore.json').read_text())['passed']
        checkpoint = directory / 'step_02000_locked.pt'
        record = dict(checkpoint=str(checkpoint), sha256=sha(checkpoint), step=2000,
                      training_source='v33 independent C0 clean-only training',
                      source_revision=attempt, registration_utc=now(), training_job=status['job_id'])
        if method in lock['models']:
            assert lock['models'][method]['sha256'] == record['sha256']
        else:
            lock['models'][method] = record
            write(path, lock)
            print('Registered', method, record['sha256'])


if __name__ == '__main__':
    main()
