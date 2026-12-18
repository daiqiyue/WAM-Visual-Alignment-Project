"""Verify the 140 existing native 20k trajectories against the fixed manifest."""

from collections import Counter
import csv
import os
from pathlib import Path

from v33.common import ROOT, now, sha, write
from v94_parallel_predictive_evaluation.result_audit.audit import check_trial, read
from v121_adapter_interpolation import evaluation as reference

from .prepare import BASE, LAST
from .storage import completed_10k_credit


ARCHIVE=ROOT/'alignment/v110_key_selected_evaluation/full_results/rollouts.csv'
PROOF=BASE/'native_control_verified.json'


def audit():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and not PROOF.exists()
    manifest,protocol=reference.checked()
    with ARCHIVE.open(newline='') as stream:
        raw=[r for r in csv.DictReader(stream) if r['arm']=='none']
    assert len(raw)==len({r['case_id'] for r in raw})==140
    old={r['case_id']:r for r in raw}
    hashes={r['checkpoint_sha256'] for r in raw}
    old_protocol={r['protocol_sha256'] for r in raw}
    assert {int(r['checkpoint_step']) for r in raw}=={LAST} and len(hashes)==len(old_protocol)==1
    model=dict(arm='none',step=LAST,sha256=hashes.pop())
    archival_protocol=old_protocol.pop()
    rows=[]
    for case in protocol['cases']:
        source=old[case['case_id']]
        metadata=Path(source['metadata'])
        row=check_trial(metadata.parent,case,model,archival_protocol,require_v94_observer=False)
        assert all(str(row[k])==str(source[k]) for k in ('metadata_sha256','executed_action_array_sha256','success','steps'))
        assert read(metadata)['checkpoint_step']==LAST
        row.update(arm='native_20k',source='v110 existing native 20k matched development')
        rows.append(row)
    assert [r['case_id'] for r in rows]==manifest['case_ids']
    assert Counter(r['suite'] for r in rows)=={'clean':20,'plus':120}
    credit=completed_10k_credit()
    receipts=(Path(__file__),ARCHIVE,reference.MANIFEST)
    write(PROOF,dict(utc=now(),job=os.environ['SLURM_JOB_ID'],model=model,
          archival_protocol=archival_protocol,fixed_protocol=protocol['identity_sha256'],
          occupied_budget_control=credit,new_evaluations=0,
          sources={str(f):sha(f) for f in receipts},rows=rows))
    print({suite:sum(r['success'] for r in rows if r['suite']==suite) for suite in ('clean','plus')},credit['released'],flush=True)


if __name__=='__main__':
    audit()
