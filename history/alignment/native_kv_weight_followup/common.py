"""Identity, previous-experiment completion, and whole-team storage guards."""

from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent.parent
PREVIOUS = ROOT/'alignment/native_kv_alignment_followup'
SHARED = Path('/path/to/shared')
ASSETS = SHARED/'assets/cosmos_visual_alignment/native_kv_weight_followup'
ARMS = ('matched_native', 'joint_current_key_value')
START, QUALIFY, UPDATES = 10000, 16, 5000
CAP, OWN_RESERVATION, OTHER_RESERVATION = 400_000_000_000, 700_000_000, 512_000_000


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.partial')
    with temp.open('w') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')
    temp.replace(path)


def done(job):
    raw = subprocess.check_output(['sacct', '-X', '-n', '-P', '-j', str(job),
                                   '-o', 'JobIDRaw,State,ExitCode'], text=True).strip()
    assert raw == f'{job}|COMPLETED|0:0', raw


def checked(require_admission=True):
    p = read(BASE/'execution_plan.json')
    assert p['identity_sha256'] == digest({k:v for k,v in p.items() if k != 'identity_sha256'})
    assert p['alignment_weight'] == .01
    for name, expected in p['sources'].items():
        assert sha(ROOT/name) == expected, name
    if require_admission:
        admitted = read(BASE/'admission.json')
        done(admitted['cpu_job'])
        assert admitted['status'] == 'completed'
        assert admitted['execution_plan'] == p['identity_sha256']
        assert admitted['parent_evaluation_completed']
        assert admitted['capacity']['projected_bytes'] <= CAP
    return p


def parent_completed():
    """Require all old cases and the actual independent final report, never a subset."""
    from native_kv_alignment_followup.segments import checked as parent_plan
    from native_kv_alignment_followup.results_review import verify_counts
    p = parent_plan()
    result = read(PREVIOUS/'development/summary.json')
    evaluation = read(PREVIOUS/'development/plan.json')
    assert result['plan'] == evaluation['identity_sha256']
    assert evaluation['training_plan'] == p['identity_sha256']
    verify_counts(result)
    cases = read(PREVIOUS/'development_contract.json')['case_ids']
    assert [r['case_id'] for r in result['rows'] if r['arm'] == 'joint_current_kv'] == cases
    for path, expected in result['proof_sources'].items():
        assert sha(path) == expected, path
    dispatch = read(PREVIOUS/'development/dispatch.json')
    assert dispatch['status'] == 'both_fixed_endpoints_independently_verified'
    done(dispatch['cpu_job'])
    report = read(PREVIOUS/'results_review/LATEST.json')
    done(report['cpu_job'])
    assert report['status'] == 'completed_report_of_all_fixed140_verified_trials'
    assert report['metrics'] == result['metrics'] and report['versus_parent'] == result['versus_parent']
    for path, entry in report['inputs'].items():
        assert sha(path) == sha(entry['snapshot']) == entry['sha256'], path
    return dict(evaluation_plan=evaluation['identity_sha256'],
                summary_sha256=sha(PREVIOUS/'development/summary.json'),
                report_sha256=sha(PREVIOUS/'results_review/LATEST.json'),
                report_job=report['cpu_job'], dispatch_job=dispatch['cpu_job'],
                completed_candidate_rollouts=140, reused_native_control_rollouts=140,
                previous_unused_reservation_released_only_after_full_completion=True)


@contextmanager
def storage_room():
    # Only the unused reserve for the now-completed previous trial is released.
    # Its checkpoint/video bytes remain in actual whole-team du usage.
    completion = parent_completed()
    with (ROOT/'alignment/v107_action_key_main/storage.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        actual = int(subprocess.check_output(['du', '-sx', '-B1', '--', str(SHARED)], text=True).split()[0])
        own = int(subprocess.check_output(['du', '-sx', '-B1', '--', str(ASSETS)], text=True).split()[0]) if ASSETS.exists() else 0
        assert own <= OWN_RESERVATION, (own, OWN_RESERVATION)
        forecast = actual + max(0, OWN_RESERVATION-own) + OTHER_RESERVATION
        assert forecast <= CAP, (actual, own, forecast, CAP)
        try:
            yield dict(allocated_bytes=actual, own_bytes=own, own_max_bytes=OWN_RESERVATION,
                       other_inflight_bytes_reserved=OTHER_RESERVATION,
                       projected_bytes=forecast, limit=CAP, previous_trial=completion)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def snapshot(out, p):
    for relative in p['sources']:
        source = ROOT/relative
        dest = out/'source_snapshot'/relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        if source.resolve().is_relative_to(SHARED.resolve()):
            dest.symlink_to(source.resolve())
        else:
            dest.write_bytes(source.read_bytes())
