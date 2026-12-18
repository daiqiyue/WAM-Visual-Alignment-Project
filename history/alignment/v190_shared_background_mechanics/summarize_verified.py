"""Summarize the completed physical audit with the expected telemetry record."""

from unittest.mock import patch

from v33.common import now, sha, write
from v110_key_selected_evaluation.dispatch_ood import observe
from v160_control_change_replay.readback import first_clean_object

from . import replay


def main():
    base = replay.BASE
    proof_path = base / 'verified.json'
    proof = replay.engine.read(proof_path)
    assert proof['job'] == '7206059' and observe('7206059') == ('COMPLETED', '0:0')
    assert observe('7206060') == ('FAILED', '1:0')
    audit_log = base / 'verify-7206060.log'
    assert '36 original action sequences reverified' in audit_log.read_text()
    assert "KeyError: 'subjects'" in audit_log.read_text()
    actual = base / 'GPU_7206059' / 'completed.json'
    assert sha(actual) == proof['receipt_sha256'] and len(replay.engine.read(actual)['hashes']) == 36
    with patch.multiple(replay.engine, BASE=base, PLAN=replay.PLAN):
        plan = replay.engine.checked()
    assert proof['paired_clean'] == plan['paired_clean'] and len(proof['paired_clean']) == 9
    assert proof['new_scored_rollouts'] == proof['training_updates'] == 0
    with patch.object(replay, 'first_clean_object', lambda record: first_clean_object(record['telemetry'])):
        replay.summarize()
    write(base / 'summary_readback_receipt.json', dict(utc=now(), original_audit_job='7206060', original_gpu_job='7206059',
          original_cpu_log_sha256=sha(audit_log), verified_trajectories_sha256=sha(proof_path),
          mechanics_sha256=sha(base / 'mechanics.json'), original_actions_replayed_again=0))


if __name__ == '__main__':
    main()
