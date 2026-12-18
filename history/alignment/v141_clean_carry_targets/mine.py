"""Find clean pre-grasp targets defined by demonstrated closure and lift motion."""

from collections import defaultdict
import os
from pathlib import Path

import numpy as np

from v6.data import Windows
from v33.common import ROOT, now, sha, write
from v128_clean_motion_prior.retrieval import read_episode
from v137_event_waypoint.mine import transitions


BASE = Path(__file__).resolve().parent
LEAD = 8
FIRST_CLOSE_STEPS = 20
LIFT_METRES = .025
MIN_APERTURE_ABOVE_FLOOR = .004


def parse_trajectory(state, action):
    assert state.shape==(len(action),8) and action.shape[1]==7 and np.isfinite(state).all()
    aperture = np.abs(state[:,6] - state[:,7])
    closed = action[:,6] < .5
    events=[]; settled=[]
    for event in transitions(action):
        start = int(event)
        anchor, end = start-LEAD, start+FIRST_CLOSE_STEPS
        if not closed[start] or anchor<0 or end>len(action) or closed[anchor:start].any() or not closed[start:end].all():
            continue
        after = state[start+4:end,2]
        # A high three-frame median is less sensitive than one recorded peak.
        heights = np.lib.stride_tricks.sliding_window_view(after,3)
        lift = float(np.max(np.median(heights,axis=1)) - np.median(state[start:start+4,2]))
        middle = aperture[start+8:end]
        settled.extend(float(x) for x in middle)
        control = np.r_[state[anchor],state[anchor,:6]-state[max(0,anchor-4),:6]]
        events.append(dict(anchor=anchor,close_step=start,lift_metres=lift,settled_aperture=float(np.median(middle)),
                           observed_state_and_pose_change=control.tolist()))
    return events, settled


def collect(split):
    data = Windows(split)
    events, apertures, ep = [], [], set()
    for item in data.episodes:
        episode = item['episode_index']
        state, actions = read_episode(data,item)
        rows, values = parse_trajectory(state,actions)
        ep.add(episode)
        apertures.extend(values)
        events.extend(dict(**row,episode=episode,task=item['task_index'],length=item['length'],split=split) for row in rows)
    return events, apertures, ep


def label(rows, floor):
    return [dict(**r,large_lift_and_retained_aperture=(r['lift_metres']>=LIFT_METRES and r['settled_aperture']>=floor+MIN_APERTURE_ABOVE_FLOOR)) for r in rows]


def describe(rows, scale):
    pos,neg = ([r for r in rows if r['large_lift_and_retained_aperture']==wanted] for wanted in (True,False))
    nearby = defaultdict(list)
    for r in neg:
        nearby[r['task']].append(r)
    pairs=[]
    for r in pos:
        legal = [other for other in nearby[r['task']] if other['episode']!=r['episode']]
        if not legal:
            continue
        anchor = np.array(r['observed_state_and_pose_change'])[:6]
        block = np.array([q['observed_state_and_pose_change'][:6] for q in legal])
        distance = np.sqrt(np.mean(((block-anchor)/scale)**2,axis=1))
        match = int(distance.argmin()); selected=legal[match]
        pairs.append(dict(positive_episode=r['episode'],positive_anchor=r['anchor'],negative_episode=selected['episode'],
                          negative_anchor=selected['anchor'],task=r['task'],normalized_pose_RMS=float(distance[match])))
    return dict(events=len(rows),task_counts={i:{'positive':sum(r['task']==i for r in pos),'negative':sum(r['task']==i for r in neg)} for i in range(10)},
                positive=len(pos),negative=len(neg),episode_count=len({r['episode'] for r in rows}),
                opposite_label_other_demo_pairs=len(pairs),paired_task_count=len({r['task'] for r in pairs}),
                median_normalized_pose_RMS=float(np.median([r['normalized_pose_RMS'] for r in pairs])) if pairs else None,
                nearest_opposite_pairs=pairs)


def tests():
    state=np.zeros((64,8)); action=np.ones((64,7)); action[18:42,-1]=0
    state[:,6]=.015;state[:,7]=-.015;state[26:35,2]=.04
    eligible, samples = parse_trajectory(state,action)
    assert len(eligible)==1 and eligible[0]['anchor']==10 and len(samples)==12
    assert label(eligible,0.001)[0]['large_lift_and_retained_aperture']
    assert not label(eligible,0.035)[0]['large_lift_and_retained_aperture']
    action[28,-1]=1
    assert parse_trajectory(state,action)[0]==[]
    return dict(anchor_only_before_command=True,train_aperture_floor_applied=True,complete_closed_interval_required=True)


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    train, closed_apertures, train_ep=collect('train')
    val, _, val_ep=collect('validation')
    assert (len(train_ep),len(val_ep))==(308,71) and not train_ep&val_ep
    floor=float(np.quantile(closed_apertures,.05))
    scale=np.maximum(np.std([r['observed_state_and_pose_change'][:6] for r in train],axis=0),.015)
    rows={split:label(raw,floor) for split,raw in (('train',train),('validation',val))}
    aggregates={k:describe(r,scale) for k,r in rows.items()}
    source=(Path(__file__),ROOT/'dataset_split_v3.json',ROOT/'alignment/v137_event_waypoint/mine.py',
            ROOT/'alignment/v128_clean_motion_prior/retrieval.py')
    out=BASE/'completed.json';assert not out.exists()
    write(out,dict(utc=now(),job=os.environ['SLURM_JOB_ID'],status='complete_original_clean_label_audit',
                   sources_sha256={str(f):sha(f) for f in source},tests=tests(),clean_only=True,Plus_data_read=False,
                   physical_label='Proxy: upward gripper translation under sustained close, with aperture retained above a train-only low percentile. It is not a measured contact or true object trajectory.',
                   thresholds=dict(anchor_before_close=LEAD,minimum_closed=FIRST_CLOSE_STEPS,lift_metres=LIFT_METRES,
                                   train_aperture_q05=floor,margin=MIN_APERTURE_ABOVE_FLOOR),
                   episodes=dict(train=len(train_ep),validation=len(val_ep),disjoint=True),metrics=aggregates,
                   per_event=rows,no_policy_updates=True,rollouts=0))
    for name, metric in aggregates.items():
        print(name,{k:v for k,v in metric.items() if k!='nearest_opposite_pairs'},flush=True)


if __name__=='__main__':
    tests();main()
