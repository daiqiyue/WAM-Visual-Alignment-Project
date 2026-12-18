"""Exercise the observed submit-cap failure without making any Slurm calls."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from . import recovery_tail as implementation
from .common import BASE, read, sha, write


@patch.dict(implementation.os.environ,{'SLURM_JOB_ID':'LOCAL_CPU_FIXTURE_NO_ALLOCATION'})
def main():
    live_source = sha(BASE/'recovery_tail.py')
    admitted = read(BASE/'submission_recovery/tail_admission.json')
    assert live_source == admitted['source_sha256']
    original_jobs = {key:str(i+1) for i,key in enumerate(
        ('qualification','qualification_audit','training','training_audit','state_audit','curves'))}
    submissions = []
    replies = [SimpleNamespace(returncode=1,stdout='',stderr='QOSMaxSubmitJobPerUserLimit'),
               SimpleNamespace(returncode=1,stdout='',stderr='QOSMaxSubmitJobPerUserLimit'),
               SimpleNamespace(returncode=0,stdout='987654321\n',stderr='')]
    def fake_run(args,**kwargs):
        assert args[0] == 'sbatch' and 'EVAL_CPU.sbatch' in args[-1]
        assert not any(arg.startswith('--dependency=') for arg in args)
        submissions.append(args)
        return replies.pop(0)
    with TemporaryDirectory(prefix='kv-accepted-chain-fixture-') as temp:
        root = Path(temp)
        out = root/'recovery'
        out.mkdir()
        write(root/'submission.json',dict(jobs=original_jobs.copy(),events=[]))
        with patch.multiple(implementation,BASE=root,ROOT=root,OUT=out), \
             patch.object(implementation,'accounting',return_value=('COMPLETED','0:0')), \
             patch.object(implementation.subprocess,'run',side_effect=fake_run):
            assert implementation.submit_missing('development_dispatch','EVAL_CPU.sbatch',[],'6') is None
            ledger = read(root/'submission.json')
            assert ledger['jobs'] == original_jobs and len(ledger['events']) == 2
            assert implementation.submit_missing('development_dispatch','EVAL_CPU.sbatch',[],'6') == '987654321'
            ledger = read(root/'submission.json')
            assert all(ledger['jobs'][k] == v for k,v in original_jobs.items())
            assert len(ledger['events']) == 3 and len(submissions) == 3
            try:
                implementation.submit_missing('development_dispatch','EVAL_CPU.sbatch',[],'6')
                raise RuntimeError('duplicate stage accepted')
            except AssertionError:
                pass
            assert len(submissions) == 3
        with patch.multiple(implementation,BASE=root,ROOT=root,OUT=out), \
             patch.object(implementation,'accounting',return_value=('PENDING','0:0')), \
             patch.object(implementation.subprocess,'run') as forbidden:
            try:
                implementation.submit_missing('results','EVAL_CPU.sbatch',[],'987654321')
                raise RuntimeError('uncompleted predecessor accepted')
            except AssertionError:
                pass
            forbidden.assert_not_called()
        with patch.multiple(implementation,BASE=root,ROOT=root,OUT=out), \
             patch.object(implementation,'accounting',return_value=('COMPLETED','0:0')), \
             patch.object(implementation.subprocess,'run',return_value=SimpleNamespace(
                 returncode=1,stdout='',stderr='invalid script configuration')) as rejected:
            try:
                implementation.submit_missing('results','EVAL_CPU.sbatch',[],'987654321')
                raise AssertionError('non-quota error silently retried')
            except RuntimeError as error:
                assert str(error) == 'invalid script configuration'
            assert rejected.call_count == 1
            ledger = read(root/'submission.json')
            assert 'results' not in ledger['jobs'] and len(ledger['events']) == 4
    assert sha(BASE/'recovery_tail.py') == live_source
    write(BASE/'submission_recovery/local_quota_retry_checks.json',dict(
        source_sha256=live_source,live_recovery_cpu=admitted['cpu_job'],
        both_legal_CPU_quota_rejections_return_wait_without_aborting=True,
        later_retry_adds_exactly_one_missing_job=True,all_original_job_IDs_preserved=True,
        duplicate_stage_rejected_before_submit=True,uncompleted_predecessor_rejected_before_submit=True,
        nonquota_error_preserved_and_not_retried=True,actual_Slurm_calls=0,new_GPU_calls=0,
        scope='Local CPU fixtures with mocked sbatch; actual accepted-job/dependency recovery is separate recorded evidence.'))
    print('LIVE_RECOVERY_SOURCE_QUOTA_RETRY_CHECKS_PASSED_NO_SLURM_CALLS',flush=True)


if __name__=='__main__':
    main()
