"""Validate summary wiring on archived results in a disposable directory.

No new policy result is created. Archived contact policies exercise the new
reader/paired-summary code; synthetic labels are confined to the temporary dir.
"""

import copy
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from .common import BASE, ROOT, read, sha, write
from . import development


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    source=ROOT/'alignment/v216_contact_direct/development'
    original=read(source/'matched_15000_verified.json')
    candidate=source/'bilateral_contact'
    receipt_sources={str(source/'matched_15000_verified.json'):sha(source/'matched_15000_verified.json')}
    plan=dict(identity_sha256='cpu_summary_fixture_only',protocol=original['protocol'],
              matched_native_sha256=original['checkpoints']['matched_native'],
              parent_sha256=original['checkpoints']['v184_parent_10k'],
              point=dict(receipt=dict(sha256=original['checkpoints']['bilateral_contact'])))
    with TemporaryDirectory(prefix='cosmos-summary-wiring-') as directory:
        out=Path(directory)
        for i in range(7):
            path=candidate/f'verified_shard{i}.json'
            receipt_sources[str(path)]=sha(path)
            rows=copy.deepcopy(read(path)['rows'])
            assert all(r['arm']=='contact_heatmap_15k' for r in rows)
            for r in rows:
                r['arm']=development.ARM
                r['source']='CPU fixture from archived contact; no new policy rollout'
            write(out/f'verified_shard{i}.json',dict(eval_plan_sha256=plan['identity_sha256'],rows=rows))
        with patch.object(development,'OUT',out):
            development.summarize(plan)
        result=read(out/'summary.json')
        for group, expected in original['metrics'].items():
            actual=result['metrics'][group]
            for key in ('wins','losses','net_percentage_points'):
                assert actual[key]==expected[key], (group,key)
            assert actual['successes']['contact_native_15k']==expected['successes']['contact_native_15k']
            assert actual['successes'][development.ARM]==expected['successes']['contact_heatmap_15k']
        # Incorrect checkpoint/protocol identity must be rejected before summary.
        bad=read(out/'verified_shard0.json')
        bad['rows'][0]['checkpoint_sha256']='incorrect_checkpoint'
        write(out/'verified_shard0.json',bad)
        with patch.object(development,'OUT',out):
            try:
                development.summarize(plan)
            except AssertionError:
                pass
            else:
                raise AssertionError('Wrong candidate checkpoint was accepted')
    write(BASE/'evaluator_cpu_fixture.json',dict(job=os.environ['SLURM_JOB_ID'],passed=True,
          archived_pair_counts_wins_losses_exact=True,wrong_candidate_checkpoint_rejected=True,
          source_sha256=receipt_sources,
          new_rollouts=0,new_candidate_control_results=False,
          scope='Only archived contact policies used in temporary files to test summary code. Not current KV policy performance.'))
    print('EVALUATOR_ARCHIVED_CPU_FIXTURE_PASSED_NO_NEW_POLICY_RESULTS',flush=True)


if __name__=='__main__':
    main()
