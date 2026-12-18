"""Blend wrist and object endpoint corrections into the first approach."""

from pathlib import Path

import numpy as np

from research_week_20261204.grasp_aware_retrieval.selection import SOURCE
from research_week_20261204.grasp_handoff.model import read, sha

HERE = Path(__file__).resolve().parent
W = HERE.parent
ARMS = ('base','wrist','visual','oracle')


def schedule(task, library, names):
    proof = read(SOURCE/'verified.json')
    source, = SOURCE.glob(f'CPU_*_t{task}/completed.json')
    assert sha(source) == proof['sources'][str(source)]
    train = {v['e']:len(v['cmd']) for v in library}
    events = {}
    for row in read(source)['rows']:
        eid = row['episode']
        if eid not in train:
            continue
        assert row['split'] == 'train' and eid not in events
        a = min(row['labels'], key=lambda q: (q['contact_step'], q['target']))
        contact = int(a['contact_step'])
        onset = max(0, (contact-32)//8*8)
        assert 0<=onset<contact<train[eid] and a['target'] in names
        events[eid]=dict(onset=onset,contact=contact,subject=a['target'],role=names.index(a['target']))
    assert events.keys()==train.keys()
    return events


def smooth(u):
    u=np.clip(u,0.,1.)
    return u*u*(3.-2.*u)


def bounded(v):
    return v*min(1., .05/max(1e-12,float(np.linalg.norm(v))))


def remap(source, old, event, wrist, target):
    onset,contact=event['onset'],event['contact']
    clock=np.arange(len(old))
    anchor=bounded(wrist[:3]-source['pose'][onset,:3]-old[onset])
    phase=smooth((clock-onset)/(contact-onset))
    wrist_phase=4.*phase*(1.-phase)
    update=wrist_phase[:,None]*anchor
    object_bias=np.zeros(3)
    if target is not None:
        object_bias=bounded(target-source['points'][event['role']]-old[contact])
        band=phase*(1.-smooth((clock-contact-8)/16))
        update+=band[:,None]*object_bias
    result=old+update
    np.testing.assert_array_equal(result[:onset+1],old[:onset+1])
    np.testing.assert_array_equal(result[contact+24:],old[contact+24:])
    info=dict(wrist_shift_cm=(100*anchor).tolist(),object_shift_cm=(100*object_bias).tolist(),
              max_shift_cm=float(100*np.linalg.norm(update,axis=1).max()))
    return result,info
