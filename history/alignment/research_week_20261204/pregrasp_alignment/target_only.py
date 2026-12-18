"""Reuse exact reset and prefix checks for a target-only experimental arm."""

import csv
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from v33.common import sha, write
from . import clean
from .anchors import HERE, bounded, smooth

ARMS=('base','visual','oracle')


def target_alignment(source, old, event, wrist, target):
    assert target is not None
    onset,contact=event['onset'],event['contact']
    k=np.arange(len(old))
    move=bounded(target-source['points'][event['role']]-old[contact])
    band=smooth((k-onset)/(contact-onset))*(1.-smooth((k-contact-8)/16))
    updated=old+band[:,None]*move
    np.testing.assert_array_equal(updated[:onset+1],old[:onset+1])
    np.testing.assert_array_equal(updated[contact+24:],old[contact+24:])
    return updated,dict(wrist_shift_cm=[0.,0.,0.],object_shift_cm=(100*move).tolist(),
                        max_shift_cm=float(100*np.linalg.norm(move)))


def run(task,out):
    # Instrument only the clean comparison harness. The controller function above
    # is a regular stateless mapping and can also be called by online policy code.
    with patch.multiple(clean, ARMS=ARMS, remap=target_alignment):
        clean.run(task,out)
    got=out/f'task_{task}/verified.json'
    record=json.loads(got.read_text())
    record['sources'].update({str(p):sha(p) for p in (Path(__file__),HERE/'target_only_protocol.md')})
    write(got,record)


def report(out):
    original=HERE/'clean_7575485/verified.json'
    assert json.loads(original.read_text())['completed_clean_replays']==280
    result=[]
    for t in range(10):
        entry=json.loads((out/f'task_{t}/verified.json').read_text())
        assert all(sha(f)==h for f,h in entry['sources'].items())
        result.extend(entry['rows'])
    assert len({(r['episode'],r['arm']) for r in result})==len(result)==210
    ref={r['episode']:r for r in result if r['arm']=='base'}
    scores={}
    focus={}
    for a in ARMS:
        arm={r['episode']:r for r in result if r['arm']==a}
        assert arm.keys()==ref.keys()
        scores[a]=dict(success=sum(r['success'] for r in arm.values()),acquired=sum(r['acquired'] for r in arm.values()),
                       gains=sorted(e for e,r in arm.items() if r['success'] and not ref[e]['success']),
                       losses=sorted(e for e,r in arm.items() if not r['success'] and ref[e]['success']))
        focus[a]={str(e):arm[e]['success'] for e in (98,264,339,234)}
    assert scores['base']['success']==53 and scores['base']['acquired']==69
    cols=('task','episode','arm','source','executed','success','acquired','stable_contact','commands')
    with (out/'cases.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,cols,extrasaction='ignore')
        writer.writeheader()
        writer.writerows(result)
    eligible={a:scores[a]['success']>=56 and scores[a]['acquired']>=69 for a in ARMS if a!='base'}
    info=dict(n=70,scores=scores,eligible=eligible,prior_common_losses=focus,new_plus_rollouts=0,
              cases=sha(out/'cases.csv'))
    write(out/'verified.json',info)
    print(info,flush=True)


if __name__=='__main__':
    if sys.argv[1]=='report':
        report(Path(sys.argv[2]))
    else:
        run(int(sys.argv[1]),Path(sys.argv[2]))
