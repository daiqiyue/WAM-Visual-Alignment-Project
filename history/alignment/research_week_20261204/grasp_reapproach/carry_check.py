"""Detect persistent empty closure using a clean donor's expected carrying phase."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import os
from pathlib import Path
import sys

import numpy as np

from ..camera_geometry_gate.qualify import read, sha, write
from ..first_grasp_gate import shadow as original
from ..layout_support_diagnostic.closure_timing import read_bank
from ..later_grasp_gate import hold_loss, hold_loss_shadow
from .return_retry import HERE


PACKET = 8
LOCK = HERE/'carry_check_lock.json'
BASE = hold_loss_shadow.HERE/'direct_verified.json'


def schedule(commands, labels):
    closed = np.asarray(commands)>0
    edges = np.flatnonzero(np.diff(np.r_[False,closed,False]))
    pairs = {(int(row['contact_step']),int(row['motion_step']),row['target']) for row in labels}
    output = {}
    for start,end in zip(edges[::2],edges[1::2],strict=True):
        events = [(a,b,role) for a,b,role in pairs if start <= a <= b < end]
        roles = {role for _,_,role in events}
        if len(roles) != 1:
            continue
        role, = roles
        moved = min(b for _,b,_ in events)
        first = ((max(start+16,moved)+PACKET-1)//PACKET)*PACKET
        for tick in range(first+PACKET,int(end),PACKET):
            output[tick] = role
    return output


def widths(history):
    samples = np.asarray(history)
    assert samples.ndim == 2 and samples.shape[1] == 8 and np.isfinite(samples).all()
    return samples[:,6]-samples[:,7]


def calibrate(out):
    _,events,_ = read_bank()
    values = defaultdict(dict)
    records = []
    sources = {}
    for task,row,commands,history,sources,recovered in hold_loss.clean_examples():
        e = row['episode']
        stage = schedule(commands,events[task][e]['labels'])
        width = widths(history)
        candidates = [(role,float(max(width[t//PACKET-1:t//PACKET+1])))
                      for t,role in stage.items() if t//PACKET<len(width)]
        by_role = defaultdict(list)
        for role,v in candidates:
            by_role[role].append(v)
        record = dict(task=task,episode=e,split=row['split'],roles={k:min(v) for k,v in by_role.items()},
                      recovered_clean_actions_sha256=recovered)
        for role,v in record['roles'].items():
            values[task,role].setdefault(row['split'],{})[e] = v
        records.append(record)
    assert len(records) == len({r['episode'] for r in records}) == 378
    support = {}
    for (task,role),split in sorted(values.items()):
        train,validation = (split.get(part,{}) for part in ('train','validation'))
        floor = float(np.quantile(list(train.values()),.05,method='lower')) if len(train)>=10 else None
        false = sorted(e for e,v in validation.items() if floor is not None and v < floor)
        support[f'{task}/{role}'] = dict(task=task,role=role,floor_m=floor,train=len(train),validation=len(validation),
                                       false_returns=false,eligible=len(validation)>=5 and floor is not None and not false)
    files = (Path(__file__),Path(hold_loss.__file__),HERE/'carry_check.md',HERE/'CARRY_CHECK_CPU.sbatch')
    sources.update({str(p):sha(p) for p in files})
    out.mkdir()
    write(out/'verified.json',dict(sources=sources,roles=support,rows=records,train_episodes=308,validation_episodes=70,
           plus_training_inputs=0,new_policy_scores=0))
    print('Clean expected carry',len(support),'eligible',sum(r['eligible'] for r in support.values()),flush=True)


def freeze(calibration):
    checked = read(calibration)
    assert all(sha(Path(k)) == v for k,v in checked['sources'].items())
    assert checked['plus_training_inputs'] == 0 and checked['train_episodes'] == 308 and checked['validation_episodes'] == 70
    parent = read(hold_loss_shadow.LOCK)
    assert parent['plus_training_inputs'] == 0 and len(parent['cases']) == 320
    files = (Path(__file__),calibration,hold_loss_shadow.LOCK,BASE,original.PLAN,
             HERE/'CARRY_CHECK_CPU.sbatch',HERE/'carry_check.md')
    write(LOCK,dict(sources={str(p):sha(p) for p in files},cases=parent['cases'],prior_switches=parent['switches'],
          roles={k:v for k,v in checked['roles'].items() if v['eligible']},plus_training_inputs=0,new_policy_scores=0))


def eligible_ticks(commands, donors, schedules, roles, limit):
    possible = []
    for e,sequence in donors.items():
        n = min(len(sequence),limit)
        miss = np.flatnonzero(sequence[:n]!=commands[:n])
        possible.append((e,int(miss[0]) if len(miss) else n,n))
    ticks = sorted({i for notes in schedules.values() for i in notes if i<=limit})
    outcomes = []
    for tick in ticks:
        alive = [e for e,match,n in possible if match>=min(tick,n)]
        # A donor that has already ended is evidence against a common active carry.
        if not alive or any(len(donors[e]) <= tick for e in alive):
            continue
        current = {schedules[e].get(tick) for e in alive}
        if len(current)==1:
            role = next(iter(current))
            if role in roles:
                outcomes.append((tick,role,alive))
    return outcomes


def shadow(task,out):
    import torch
    from expanded_plus.protocol import CONFIG,VENDOR
    from simulator_logging import prepare_simulator_logging

    assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and os.environ['MUJOCO_GL'] == 'disable'
    plan, panel = read(LOCK), original.checked()
    assert all(sha(Path(p)) == h for p,h in plan['sources'].items())
    bank,events,_ = read_bank()
    schedules = {e:schedule(commands,events[task][e]['labels']) for e,commands in bank[task].items()}
    roles = {v['role']:v['floor_m'] for v in plan['roles'].values() if v['task']==task}
    out.mkdir()
    prepare_simulator_logging(out)
    sys.path.insert(0,str(VENDOR))
    os.environ['LIBERO_CONFIG_PATH'] = str(CONFIG)
    torch.set_num_threads(1)
    from libero.libero.envs.env_wrapper import ControlEnv

    rows = []
    for cid in plan['cases']:
        item = panel['records'][cid]
        case, receipt = item['case'],Path(item['receipt'])
        if case['task_index'] != task:
            continue
        assert sha(receipt) == item['digest']
        ref = read(receipt)
        proposals, opportunities = [], []
        if ref['choice']=='retrieval' and roles:
            path = receipt.with_name('actions.npy')
            assert sha(path)==ref['assets']['actions.npy']
            actions = np.load(path,allow_pickle=False)
            end = min(len(actions),plan['prior_switches'].get(cid,len(actions)))-1
            opportunities = eligible_ticks(actions[:,6],bank[task],schedules,roles,end)
            if opportunities:
                hand = original.prefix_pose(case,ControlEnv,actions,receipt,opportunities[-1][0])
                aperture = widths(hand)
                for tick,role,alive in opportunities:
                    a = float(max(aperture[tick//PACKET-1:tick//PACKET+1]))
                    if a < roles[role]:
                        proposals.append(dict(tick=tick,role=role,aperture_m=a,floor_m=roles[role],donors=alive))
        rows.append(dict(case=cid,category=case['category'],eligible_times=len(opportunities),
                         new_return=next(iter(proposals),None),native=ref['choice']!='retrieval'))
        print('Carry shadow',cid,len(opportunities),len(proposals),flush=True)
    write(out/'verified.json',dict(lock=sha(LOCK),task=task,rows=rows,plus_training_inputs=0,new_policy_scores=0))


def report():
    plan = read(LOCK)
    rows,sources = [],{}
    for task in range(10):
        path, = HERE.glob(f'carry_shadow_{task}_CPU_*/verified.json')
        proof = read(path)
        assert proof['lock']==sha(LOCK) and proof['task']==task and proof['plus_training_inputs']==0
        rows.extend(proof['rows'])
        sources[str(path)] = sha(path)
    assert sorted(r['case'] for r in rows) == plan['cases']
    reference = {row['case']:row for row in read(BASE)['rows']}
    proposals = [dict(r,prior_success=bool(reference[r['case']]['later_grasp'])) for r in rows if r['new_return']]
    write(HERE/'carry_shadow_verified.json',dict(lock=sha(LOCK),sources=sources,rows=rows,proposals=proposals,
          eligible=sum(r['eligible_times']>0 for r in rows),plus_training_inputs=0,new_policy_scores=0))
    print('Planned carry proposals',len(proposals),Counter(r['prior_success'] for r in proposals),flush=True)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('calibrate','freeze','shadow','report'))
    p.add_argument('--task',type=int)
    p.add_argument('--path',type=Path)
    args = p.parse_args()
    if args.mode == 'calibrate':
        calibrate(args.path)
    elif args.mode == 'freeze':
        freeze(args.path)
    elif args.mode == 'shadow':
        shadow(args.task,args.path)
    else:
        report()
