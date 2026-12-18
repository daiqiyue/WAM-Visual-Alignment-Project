"""Independent CPU gate for the execution amendment after full main proof.

Never substitute a queued gate for actual completion of its checks.
"""
import json
import os
from pathlib import Path

from v33.common import ROOT, now, sha, write
from v107_action_key_main.common import BASE as MAIN, plan
from v107_action_key_main.runtime_recovery.masked_execution import checked_amendment, MANIFEST

BASE = Path(__file__).parent
DIAGNOSTIC_STEPS = {17, 101, 1000, 5000, 10000, 15000, 20000}


def inspect_trace(arm, rows):
    assert [r['step'] for r in rows] == list(range(17, 20001))
    diagnostics = [r for r in rows if r['diagnostics'] is not None]
    expected = DIAGNOSTIC_STEPS if arm == 'none' else DIAGNOSTIC_STEPS - {15000}
    assert {r['step'] for r in diagnostics} == expected and len(diagnostics) == len(expected)
    for row in diagnostics:
        evidence = row['diagnostics']
        assert evidence['action_to_native_H17'] > 0 and evidence['GT_future_in_actor'] is False
        if arm != 'none':
            assert evidence['auxiliary_to_video_LoRA'] > 0
    exemptions = [r for r in rows if 'diagnostic_exemption' in r]
    if arm == 'none':
        assert not exemptions
    else:
        assert len(exemptions) == 1
        row = exemptions[0]
        assert row['step'] == 15000 and row['diagnostics'] is None
        assert row['auxiliary_KL'] == 0. and row['video_loss'] is None
        exempt = row['diagnostic_exemption']
        assert exempt['reason'] == 'complete_near_future_target_unavailable_expected_zero_auxiliary_gradient'
        assert (exempt['episode_index'], exempt['frame'], exempt['episode_length']) == (158, 208, 211)
        assert exempt['policy_loss_mask_changed'] is False and exempt['optimizer_update_changed'] is False
    return dict(arm=arm, actual_logged_main_updates=len(rows), nonzero_diagnostic_steps=sorted(expected),
                masked15000_exemption_observed=(arm != 'none'), inference_future_leak_flag_at_diagnostics=False)


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    p = plan()
    amendment = checked_amendment()
    original = MAIN/'completed.json'
    proof = json.loads(original.read_text())
    assert proof['status'] == 'completed_all3_action_key20000_GPU_CPU_verified'
    assert proof['plan_sha256'] == p['identity_sha256']
    contract = json.loads((MAIN/'runtime_recovery/masked_diagnostic_review/adapter_CPU_result.json').read_text())
    assert contract['status'] == 'passed_execution_amendment_CPU' and contract['tests'] == 3
    assert contract['failures'] == contract['errors'] == 0
    jobs = json.loads((MAIN/'jobs.json').read_text())
    results = []
    for arm in ('none', 'current', 'future'):
        result = next(r for r in proof['results'] if r['arm'] == arm)
        assert result['GPU_job'] == jobs['valid_execution_handles_by_arm'][arm]['raw_job']
        if arm != 'none':
            metadata = result['execution_amendment']
            assert metadata['identity_sha256'] == amendment['identity_sha256'] and metadata['sha256'] == sha(MANIFEST)
            assert metadata['unchanged_policy_loss_mask_optimizer_and_budget'] is True
            assert metadata['abandoned_original_jobs'] == ['7177160', '7176963']
        rows, sources = [], []
        for source in result['source_run_directories']:
            path = Path(source)/'updates.jsonl'
            rows.extend(json.loads(line) for line in path.read_text().splitlines())
            sources.append(dict(path=str(path), sha256=sha(path)))
            if arm != 'none':
                receipt = json.loads((Path(source)/'execution_amendment.json').read_text())
                assert receipt['manifest_sha256'] == sha(MANIFEST)
                assert receipt['manifest_content'] == amendment
        record = inspect_trace(arm, rows)
        record['sources'] = sources
        results.append(record)
    write(BASE/'completed_execution_verified.json', dict(
        utc=now(), status='completed_main_and_actual_masked_diagnostic_execution_CPU_verified',
        CPU_job=os.environ['SLURM_JOB_ID'], original_main_completed=str(original), original_main_completed_sha256=sha(original),
        science_plan_sha256=p['identity_sha256'], amendment_sha256=amendment['identity_sha256'],
        verifier_source_sha256=sha(__file__), results=results, new_training_updates=0, new_rollouts=0,
        scope='Actual completed traces, all prelocked diagnostic points and masked15000; not control success. Earlier aborted computation remains separate.'))
    print('COMPLETED_MAIN_AND_ACTUAL_MASKED_DIAGNOSTIC_CPU_VERIFIED', flush=True)


if __name__ == '__main__':
    main()
