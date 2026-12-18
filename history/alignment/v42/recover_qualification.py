"""Audit already valid16 GPUupdates; retain original FAILED bookkeeping record."""
import importlib
import json
import os
from pathlib import Path
import subprocess
from v6.storage import checkpoint_destination, link_checkpoint
from v33.common import ROOT, SHARED, now, sha, write
from v34 import safe_storage
from .execution_v2 import BASE, execution_plan, install, location


def main():
    identity = execution_plan(); install()
    failure = json.loads((BASE / 'failures/arm_mode_path_7085565/failure.json').read_text())
    actual, metadata = Path(failure['actual_core_folder']), Path(failure['split_metadata_folder'])
    raw = subprocess.check_output(['sacct', '-j', '7085565', '-n', '-P',
        '--format=JobIDRaw,State,ExitCode,ElapsedRaw'], text=True, timeout=45)
    row = next(line.split('|') for line in raw.splitlines() if line.split('|')[0] == '7085565')
    assert row[1:3] == ['FAILED', '1:0']
    log = (BASE / 'failures/arm_mode_path_7085565/slurm.log').read_text()
    assert 'FileNotFoundError' in log and 'scratch_baseline/seed0/latest.pt' in log
    status = json.loads((actual / 'status.json').read_text())
    assert status['status'] == 'completed' and status['updates_completed'] == 20016
    assert status['resume_test']['passed'] and status['resume_test']['parameter_max_abs_difference'] == 0
    assert status['inference_test']['exact_repeat'] and status['inference_test']['routing'] == list(range(8)) * 4
    assert json.loads((metadata / 'all_state_restore.json').read_text())['passed']
    safe_storage.BASE = BASE; safe_storage.storage_check(1_000_000)
    out = location('scratch_baseline', 20016); assert not out.exists(); out.mkdir(parents=True)
    bindings = {}
    for name in ['initialization.json', 'updates.jsonl', 'protocol.json', 'coverage.json', 'smoke_actions.npy']:
        source = actual / name; assert source.is_file(); (out / name).symlink_to(source)
        bindings[str(source)] = sha(source)
    for name in ['resume_origin.json', 'all_state_restore.json', 'inference_no_label_teacher.json']:
        source = metadata / name; assert source.is_file(); (out / name).symlink_to(source)
        bindings[str(source)] = sha(source)
    for source in sorted(metadata.glob('validation_*.json')):
        (out / source.name).symlink_to(source); bindings[str(source)] = sha(source)
    assert len(list(out.glob('validation_*.json'))) == 2
    physical = (actual / 'latest.pt').resolve(); assert physical.is_relative_to(SHARED)
    destination = checkpoint_destination(out / 'step_20016_locked.pt')
    assert not destination.exists(); os.link(physical, destination)
    link_checkpoint(out / 'step_20016_locked.pt', destination); link_checkpoint(out / 'latest.pt', destination)
    status.update(status_scope='valid training core only; original outer GPUdriver FAILED1:0',
        recovered_by_CPU_job=os.environ['SLURM_JOB_ID'], original_driver_failed=True)
    write(out / 'status.json', status)
    write(out / 'locked_endpoint.json', dict(status='completed_by_CPU_recovery', step=20016,
        sha256=sha(destination), path=str(destination), no_new_model_updates=True, original_job_failed=True))
    # Exercise the same independent full-state/data/RNG verifier on consolidated aliases.
    import sys
    sys.argv = [sys.argv[0], '--arm', 'scratch_baseline', '--target', '20016']
    importlib.import_module('v42.verify').main()
    proof = BASE / 'scratch_baseline_20016_verified.json'
    write(BASE / 'qualification_recovery_completed.json', dict(status='completed', utc=now(),
        execution_v2_plan_sha256=identity['identity_sha256'], CPU_job=os.environ['SLURM_JOB_ID'],
        original_GPU_job=7085565, original_GPU_state='FAILED', original_GPU_exit_code='1:0',
        original_GPU_seconds=int(row[3]), original_failure='final archive path only, after successful core restore/sampling tests',
        valid_main_qualification_updates=16, restore_probes=2, new_GPU_updates=0, new_rollouts=0,
        evidence_file_sha256=bindings, proof=str(proof), proof_sha256=sha(proof),
        physical_checkpoint_inode_reused=True, old_checkpoint_logs_and_sources_unchanged=True))


if __name__ == '__main__':
    main()
