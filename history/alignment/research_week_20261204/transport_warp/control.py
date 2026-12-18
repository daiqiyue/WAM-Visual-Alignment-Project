"""Use a receiver-relative displacement on verified clean donor carry intervals."""

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from research_week_20261204.scene_retrieval_alignment.full_panel import read, sha
from research_week_20261204.scene_visual.commands import commands

HERE = Path(__file__).resolve().parent
W = HERE.parent
ARMS = ('base', 'receiver_feedback', 'receiver_feedforward')


def load_annotations(task):
    paths = [W/'pre_release_geometry/bank_7560010', W/'grasp_offset_transfer/bank_7560799']
    data, proof = [], {}
    for path in paths:
        p = path/f'task_{task}/records.json'
        root = path/'verified.json'
        assert sha(p) == read(root)['assets'][str(p)]
        data.append(read(p))
        proof.update({str(p):sha(p), str(root):sha(root)})
    releases, grasps = data
    assert releases['training_ids'] == grasps['train_ids']
    joined = {}
    for ep, events in releases['records'].items():
        assert int(ep) in releases['training_ids']
        for event in events:
            opening = event['release']-1
            matches = [g for g in grasps['records'].get(ep,[]) if g['end']==opening and g['goal']==event['goal']]
            if len(matches)==1:
                joined.setdefault(int(ep),[]).append(dict(opening=opening, grasp=matches[0]['start'],
                                                           receiver=event['role'], goal=event['goal']))
    return joined,proof


def smooth(x):
    return x*x*(3.-2.*x)


def offset_profile(donor, baseline, predicted, events):
    """Return the added offset in world meters for every source time."""
    n = len(baseline)
    extra = np.zeros_like(baseline)
    applied = []
    end_previous = -1
    for event in sorted(events,key=lambda e:e['opening']):
        r = event['opening']
        assert 0<r<len(donor['cmd']) and donor['cmd'][r-1,6]>0 and donor['cmd'][r,6]<0
        begin = (event['grasp']//8+2)*8
        full = (r//8)*8
        taper = full+8
        end = taper+16
        if begin < end_previous or full-begin < 16:
            continue
        goal = event['receiver']
        receiver = predicted[goal,:2] - donor['points'][goal,:2]
        delta = receiver - baseline[r,:2]
        norm = float(np.linalg.norm(delta))
        if not norm:
            continue
        delta *= min(1., .05/norm)
        for k in range(begin,min(n,end)):
            if k < full:
                u = (k-begin)/(full-begin)
            else:
                u = min(1., (end-k)/(end-taper))
            extra[k,:2] = smooth(u)*delta
        applied.append(dict(**event, begin=begin, full=full, end=end, delta_xy=delta.tolist()))
        end_previous = end
    return extra,applied


def packet(donor, baseline, extra, now, k, arm):
    if arm=='base':
        return commands(donor,baseline,now,k)
    assert arm in ARMS
    if arm=='receiver_feedback':
        return commands(donor,baseline+extra,now,k)
    ref = donor['pose'][k]
    adjust = ref[:3]+(baseline[k]+extra[k])-now[:3]
    rot = (Rotation.from_rotvec(ref[3:6])*Rotation.from_rotvec(now[3:6]).inv()).as_rotvec()
    correction = np.clip(.25*np.r_[adjust/.05,rot/.5],-.4,.4)
    result = donor['cmd'][k:k+8].copy()
    steps = k+np.arange(len(result))
    change = extra[np.minimum(steps+1,len(extra)-1),:2]-extra[steps,:2]
    transport = np.clip(change/.05,-.2,.2)
    corrected = result[:,:6]+correction
    corrected[:,:2] += transport
    result[:,:6] = np.clip(corrected,-1,1)
    assert np.isin(result[:,6],[-1,1]).all()
    result[:,6] = result[:,6]<0
    return result
