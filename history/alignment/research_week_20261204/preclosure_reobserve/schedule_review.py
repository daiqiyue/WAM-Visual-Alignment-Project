"""Check whether the live donor's closure can reproduce the diagnostic deadline."""

from collections import Counter
from pathlib import Path

import numpy as np

from ..camera_geometry_gate.qualify import read, sha, write
from ..grasp_reapproach import early_native_return, verified_empty_return
from ..layout_support_diagnostic.closure_timing import read_bank
from .extract import HERE, LOCK, locked, schedule


def main():
    clean = locked()
    diagnostic = read(early_native_return.LOCK)
    alarm = read(verified_empty_return.LOCK)
    physics = read(verified_empty_return.PHYSICS)
    by_case = {r['case']:r for r in physics['rows']}
    assert len(diagnostic['cases'])==len(alarm['cases'])==16
    bank,_,sources = read_bank()
    files = {str(p):sha(p) for p in (Path(__file__), LOCK, early_native_return.LOCK,
                                     verified_empty_return.LOCK, verified_empty_return.PHYSICS)}
    files.update({str(p):digest for p,digest in sources.items()})
    total, rows = Counter(), []
    for cid,item in diagnostic['cases'].items():
        task = by_case[cid]['task']
        roles = clean['events'][str(task)]
        parent = Path(item['parent'])
        evidence = read(parent)
        raw = parent.with_name('actions.npy')
        assert sha(raw)==evidence['assets'][raw.name]
        files[str(parent)],files[str(raw)] = sha(parent),sha(raw)
        preference = item['proposal']
        tick, subject = preference['tick'],preference['role']
        tape = np.load(raw,allow_pickle=False)[:,6]
        donors = alarm['cases'][cid]['proposal']['donors']
        assert donors and all(d in bank[task] for d in donors)
        proposed = {}
        for d in donors:
            seq = bank[task][d]
            assert len(seq)>tick and np.array_equal(seq[:tick],tape[:tick])
            proposed[str(d)] = schedule(seq,roles[str(d)]).get(tick)
        matching = sorted(d for d,event in proposed.items() if event is not None and event['role']==subject
                          and event['close_begin']==preference['close_begin'])
        rows.append(dict(case=cid,task=task,tick=tick,role=subject,compatible_donors=proposed,matching=matching))
        total['cases'] += 1
        total['any_match'] += bool(matching)
        total['every_donor_matches'] += len(matching)==len(donors)
    write(HERE/'timing_review.json',dict(sources=files,rows=rows,metrics=dict(total),plus_training_inputs=0,
          new_policy_rollouts=0,cohort_scope='previously exposed timing diagnostic used only to check deadline parity'))
    print('Live donor schedule coverage against the diagnostic: ', dict(total), flush=True)


if __name__=='__main__':
    main()
