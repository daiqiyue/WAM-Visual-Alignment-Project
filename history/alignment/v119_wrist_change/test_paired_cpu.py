"""Prove fixed case partitions and retry/reuse behavior before CPU dispatch."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from v33.common import now, sha, write

from . import dispatch_paired as dispatcher
from . import paired_audit as audit
from . import paired_evaluation as evaluation


def verify():
    lock, protocol = evaluation.checked_cases()
    rows = [case for shard in range(7) for case in evaluation.cases_for_shard(protocol, shard)]
    assert len(rows)==140 and [case['case_id'] for case in rows]==lock['case_ids']
    assert dict(Counter(case['category'] for case in rows))==lock['category_counts']
    with TemporaryDirectory() as folder:
        root = Path(folder)
        model = {'step':5000,'models':{'uniform_wrist':{'checkpoint':{'sha256':'test-hash'}}}}
        with patch.object(audit.uniform,'BASE',root):
            assert audit.uniform_route(model)=='await_uniform_selection'
            evidence = root/'production_verified.json'
            verified = dict(train_entries=20000,status='native_DINO_wrist_20000_fit_independently_verified')
            write(evidence,dict(verified,checkpoint=dict(step=5000,receipt={'sha256':'test-hash'})))
            assert audit.uniform_route(model)=='reuse_uniform_original'
            write(evidence,dict(verified,checkpoint=dict(step=20000,receipt={'sha256':'other'})))
            assert audit.uniform_route(model)=='new_exact_uniform'
        with patch.object(dispatcher,'endpoint',lambda _:root/'local'), \
             patch.object(dispatcher,'asset_arm',lambda *_:root/'shared'):
            status = root/'local/uniform_wrist/shard1/GPU_demo/status.json'
            failure = dict(status='infrastructure_error',phase='renderer_preflight',results=[],
                           error='Canonical renderer reset mismatch')
            write(status,failure)
            assert dispatcher.zero_action_failure(5000,'uniform_wrist',1,'demo',protocol)['valid_trials']==0
            case = evaluation.cases_for_shard(protocol,1)[0]
            (root/'shared/rollouts'/case['suite']/case['case_id']).mkdir(parents=True)
            assert dispatcher.zero_action_failure(5000,'uniform_wrist',1,'demo',protocol) is None
            write(status,dict(failure,phase='scoring'))
            assert dispatcher.zero_action_failure(5000,'uniform_wrist',1,'demo',protocol) is None
    files = ('paired_evaluation.py','paired_audit.py','dispatch_paired.py','PAIRED_GPU.sbatch','test_paired_cpu.py')
    result = dict(utc=now(),status='passed',verified_fixed_cases=140,
        synthetic_checks=['wait before uniform selection', 'reuse exact uniform result', 'separate step requires own result',
                          'existing case blocks auto retry','scoring phase blocks auto retry'],
        sources={name:sha(evaluation.BASE/name) for name in files},new_training_updates=0,new_rollouts=0)
    write(evaluation.BASE/'paired_eval_CPU_checks.json',result)
    return result


if __name__ == '__main__':
    print(verify(),flush=True)
