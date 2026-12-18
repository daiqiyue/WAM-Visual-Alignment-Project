"""Complete the additive CPU audit using both original validation locations."""
import importlib
import json
import os
from pathlib import Path
import subprocess
from v6.storage import checkpoint_destination, link_checkpoint
from v33.common import ROOT, digest, now, sha, write
from .execution_v2 import BASE, execution_plan, install, location


def main():
    identity = execution_plan(); install()
    resume_plan = json.loads((BASE / 'qualification_audit_resume_plan.json').read_text())
    assert resume_plan['identity_sha256'] == digest({k: v for k, v in resume_plan.items() if k != 'identity_sha256'})
    for name, expected in resume_plan['sources'].items():
        assert sha(ROOT / name) == expected, name
    failure = json.loads((BASE / 'failures/arm_mode_path_7085565/failure.json').read_text())
    actual, metadata = Path(failure['actual_core_folder']), Path(failure['split_metadata_folder'])
    out = location('scratch_baseline', 20016)
    assert out.is_dir() and not (BASE / 'scratch_baseline_20016_verified.json').exists()
    originals = {
        'initialization.json': actual / 'initialization.json', 'updates.jsonl': actual / 'updates.jsonl',
        'protocol.json': actual / 'protocol.json', 'coverage.json': actual / 'coverage.json',
        'smoke_actions.npy': actual / 'smoke_actions.npy', 'resume_origin.json': metadata / 'resume_origin.json',
        'all_state_restore.json': metadata / 'all_state_restore.json',
        'inference_no_label_teacher.json': metadata / 'inference_no_label_teacher.json',
        'validation_20000.json': metadata / 'validation_20000.json',
        'validation_20016.json': actual / 'validation_20016.json'}
    for name, source in originals.items():
        assert source.is_file(), source
        target = out / name
        if target.is_symlink():
            assert target.resolve() == source.resolve()
        else:
            assert not target.exists(); target.symlink_to(source)
    assert {p.name for p in out.glob('validation_*.json')} == {'validation_20000.json', 'validation_20016.json'}
    raw = subprocess.check_output(['sacct', '-j', '7085565,7085903', '-n', '-P',
        '--format=JobIDRaw,State,ExitCode,ElapsedRaw'], text=True, timeout=45)
    states = {p[0]: dict(state=p[1], exit_code=p[2], seconds=int(p[3])) for line in raw.splitlines()
        if (p := line.split('|'))[0] in ['7085565', '7085903']}
    assert set(states) == {'7085565', '7085903'}
    assert all(v['state'] == 'FAILED' and v['exit_code'] == '1:0' for v in states.values())
    status = json.loads((actual / 'status.json').read_text())
    assert status['status'] == 'completed' and status['updates_completed'] == 20016
    assert status['resume_test']['passed'] and status['resume_test']['parameter_max_abs_difference'] == 0
    assert status['inference_test']['exact_repeat'] and status['inference_test']['routing'] == list(range(8)) * 4
    assert json.loads((metadata / 'all_state_restore.json').read_text())['passed']
    physical = (actual / 'latest.pt').resolve(); destination = checkpoint_destination(out / 'step_20016_locked.pt')
    assert not destination.exists(); os.link(physical, destination)
    link_checkpoint(out / 'step_20016_locked.pt', destination); link_checkpoint(out / 'latest.pt', destination)
    status.update(status_scope='valid original core computation, outer GPUdriver FAILED1:0',
        original_driver_failed=True, recovered_by_CPU_job=os.environ['SLURM_JOB_ID'])
    write(out / 'status.json', status)
    write(out / 'locked_endpoint.json', dict(status='completed_by_CPU_recovery', step=20016,
        sha256=sha(destination), path=str(destination), no_new_model_updates=True, original_job_failed=True))
    import sys
    sys.argv = [sys.argv[0], '--arm', 'scratch_baseline', '--target', '20016']
    importlib.import_module('v42.verify').main()
    proof = BASE / 'scratch_baseline_20016_verified.json'
    write(BASE / 'qualification_recovery_completed.json', dict(status='completed', utc=now(),
        execution_v2_plan_sha256=identity['identity_sha256'], audit_resume_plan_sha256=resume_plan['identity_sha256'],
        CPU_job=os.environ['SLURM_JOB_ID'], prior_failed_jobs=states,
        failure_scope='GPUdriver archive path and firstCPU collection assertion; original core restored exactly',
        valid_qualification_updates=16, restore_probes=2, new_GPU_updates=0, new_rollouts=0,
        evidence_file_sha256={str(source): sha(source) for source in originals.values()},
        proof=str(proof), proof_sha256=sha(proof), physical_checkpoint_inode_reused=True,
        original_logs_checkpoints_and_sources_unchanged=True))


if __name__ == '__main__':
    main()
