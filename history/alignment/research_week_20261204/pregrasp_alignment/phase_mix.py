"""Compare original and role-relative donor assignment by manipulation phase."""

import csv
import json
import os
from pathlib import Path
import random
import sys

import h5py
import numpy as np

from v33.common import ROOT, sha, write
from v33.evaluate import array_hash
from research_week_20261204.grasp_aware_retrieval.prepare_direct import geometry_scores
from research_week_20261204.grasp_aware_retrieval.relation import compare_roles, placement_roles
from research_week_20261204.grasp_aware_retrieval.selection import SOURCE
from research_week_20261204.scene_visual.commands import commands
from research_week_20261204.scene_visual.validate import RangeFile, labels, load, prepare_simulator_logging
from research_week_20261204.scene_registered_demo.run import displacement
from .anchors import HERE, W


def schedules(task, split, name_to_id):
    originals, = SOURCE.glob(f'CPU_*_t{task}/completed.json')
    data=json.loads(originals.read_text())
    assert sha(originals)==json.loads((SOURCE/'verified.json').read_text())['sources'][str(originals)]
    ids=set(split['train_ids'])
    contacts={}
    for r in data['rows']:
        if r['episode'] not in ids:
            continue
        assert r['split']=='train'
        times={}
        for x in r['labels']:
            key=x['target']
            times[key]=min(times.get(key,9999),x['contact_step'])
        if len(times)==2:
            first,second=sorted(times,key=times.get)
            contacts[r['episode']]=dict(first=first,second=second,second_grasp=times[second])
    events=W/f'release_verification/recovery_7559921/task_{task}/records.json'
    registered={}
    for item in json.loads(events.read_text())['events']:
        e=item['episode']
        if e not in contacts or item['label']!='placed':
            continue
        tag=contacts[e]
        assert item['split']=='train' and e in ids
        if tag['first']!=item['goal'][1]:
            continue
        cut=8*((item['release']-1+16+7)//8)
        if cut+24<=tag['second_grasp']:
            candidate=dict(**tag,cut=cut,next_role=name_to_id[tag['second']])
            if e not in registered or cut<registered[e]['cut']:
                registered[e]=candidate
    return registered,events


def rollout(env, observation, pose, first, second, points, timing, active):
    live=pose(observation)
    ref=first['pose'][:,:3]
    warp=displacement(ref,np.vstack([ref[0],first['points']]),np.vstack([live[:3],points]))
    cut=timing[first['e']]['cut'] if second is not None else None
    chosen=first
    actions=[]
    index=0
    while len(actions)<520 and index<len(chosen['cmd']):
        live=pose(observation)
        if len(actions)==cut:
            chosen=second
            index=timing[second['e']]['cut']
            ref=second['pose'][:,:3]
            warp=displacement(ref,np.vstack([ref[index],second['points'][active]]),
                              np.vstack([live[:3],points[active]]))
        batch=commands(chosen,warp,live,index)
        batch[:,6]=np.where(batch[:,6]<.5,1,-1)
        stop=False
        for action in batch:
            observation,_,done,_=env.step(action.tolist())
            actions.append(action.copy())
            stop=len(actions)==520 or done or env.check_success()
            if stop:
                break
        if stop:
            break
        index+=len(batch)
    data=np.stack(actions)
    return dict(success=bool(env.check_success()),executed=len(data),commands=array_hash(data)),data


def run(t, out):
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    dest=out/f'task_{t}'
    dest.mkdir()
    prepare_simulator_logging(dest)
    os.environ['LIBERO_CONFIG_PATH']=str(ROOT/'phase1/configs/libero')
    sys.path.insert(0,str(labels.probe.mine.VENDOR))
    from libero.libero.envs.env_wrapper import ControlEnv
    from robosuite.utils.transform_utils import quat2axisangle

    def pose(obs):
        return np.r_[obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat'].copy()),obs['robot0_gripper_qpos']]

    split,lib=load(t)
    bank={r['e']:r for r in lib}
    names={k:i for i,k in enumerate(split['names'])}
    timing,labels_path=schedules(t,split,names)
    config=labels.checked()['tasks'][str(t)]
    roles=placement_roles(config['bddl'],split['names'])
    destination=dict(roles)
    raw={r['episode']:r for r in config['records']}
    preds=W/'scene_visual/GPU_7557977/validation_predictions.json'
    assert sha(preds)==json.loads((preds.parent/'verified.json').read_text())['assets'][str(preds)]
    predictions=json.loads(preds.read_text())
    stable=W/f'scene_visual/stable_7558264/task_{t}/reset.jsonl'
    baseline={r['episode']:r for line in stable.read_text().splitlines() if (r:=json.loads(line))['arm']=='dino'}
    relation_file=W/f'grasp_aware_retrieval/relation_CPU_7573566/task_{t}/trials.jsonl'
    relative={r['episode']:r for line in relation_file.read_text().splitlines() if (r:=json.loads(line))['arm']=='relation'}
    rows=[]
    with RangeFile(config['url'],byte_limit=384*1024**2) as stream,h5py.File(stream,'r') as db:
        for eid in split['val_ids']:
            assert raw[eid]['split']=='validation' and eid not in timing and predictions[str(eid)]['task']==t
            points=np.asarray(predictions[str(eid)]['dino'])
            a,b=relative[eid]['source'],baseline[eid]['source']
            eligible=a in timing and b in timing and timing[a]['first']==timing[b]['first']
            if not eligible:
                rows.append(dict(episode=eid,task=t,base=baseline[eid]['success'],same=baseline[eid]['success'],
                                 mix=baseline[eid]['success'],whole_relative=relative[eid]['success'],
                                 geometry=b,relation=a,eligible=False,reused=2))
                continue
            assert timing[a]['second']==timing[b]['second']
            target=timing[b]['next_role']
            active=np.array([target,destination[target]])
            episode=db['data'][raw[eid]['raw_demo']]
            s0,s1=episode['states'][:2]
            warm=episode['actions'][0]
            xml=episode.attrs['model_file']
            if isinstance(xml,bytes):
                xml=xml.decode()
            xml=labels.probe.relocated(xml,labels.probe.mine.VENDOR/'libero/libero')
            checks, data={},{}
            pairs={'base':(b,None),'same':(b,b)}
            if a!=b:
                pairs.update(whole_relative=(a,None),mix=(a,b))
            for tag,(first,second) in pairs.items():
                random.seed(7)
                np.random.seed(7)
                env=ControlEnv(config['bddl'],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
                try:
                    env.seed(7)
                    env.reset()
                    env.reset_from_xml_string(xml)
                    env.set_init_state(s0)
                    env.step(warm.tolist())
                    obs=env.set_init_state(s1)
                    robot=env.robots[0]
                    robot.controller.update(force=True)
                    d=env.sim.data
                    start=(env.sim.get_state().flatten(),d.ctrl,d.qacc_warmstart,pose(obs),robot.controller.goal_pos,
                           robot.controller.goal_ori,robot.gripper.current_action)
                    hand=pose(obs)
                    assert list(map(array_hash,start))==baseline[eid]['start_hashes']==relative[eid]['initial']
                    old=geometry_scores(lib,hand,points)
                    choices=compare_roles(lib,points,old,roles)
                    assert min(old,key=old.get)==b and min(choices,key=lambda c:c['relation'])['source']==a
                    checks[tag],data[tag]=rollout(env,obs,pose,bank[first],bank[second] if second is not None else None,
                                                   points,timing,active)
                finally:
                    env.close()
                if second is None:
                    expected=baseline[eid] if first==b else relative[eid]
                    assert all(checks[tag][key]==expected[key] for key in ('success','commands','executed'))
                else:
                    compare='base' if first==b else 'whole_relative'
                    cut=timing[first]['cut']
                    np.testing.assert_array_equal(data[tag][:cut],data[compare][:cut])
            if a==b:
                checks['mix']=checks['same']
                checks['whole_relative']=checks['base']
            row=dict(episode=eid,task=t,geometry=b,relation=a,eligible=True,reused=int(a==b),
                     checks=checks,**{k:v['success'] for k,v in checks.items()})
            rows.append(row)
            print(eid,a,b,row['base'],row['same'],row['mix'],flush=True)
    write(dest/'verified.json',dict(rows=rows,train_schedules=timing,
                                    inputs={str(p):sha(p) for p in (preds,labels_path,relation_file,stable,Path(__file__),
                                                                     HERE/'phase_mix_protocol.md')}))


def report(out):
    rows=[]
    for t in range(10):
        receipt=json.loads((out/f'task_{t}/verified.json').read_text())
        assert all(sha(p)==h for p,h in receipt['inputs'].items())
        rows.extend(receipt['rows'])
    assert len({r['episode'] for r in rows})==len(rows)==70
    totals={key:sum(r[key] for r in rows) for key in ('base','whole_relative','same','mix')}
    assert totals['base']==53 and totals['whole_relative']==56
    paired={key:dict(gains=[r['episode'] for r in rows if r[key]>r['base']],
                     losses=[r['episode'] for r in rows if r[key]<r['base']]) for key in ('same','mix')}
    cols=('episode','task','geometry','relation','eligible','base','whole_relative','same','mix','reused')
    with (out/'cases.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,cols,extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    info=dict(totals=totals,paired=paired,eligible=sum(r['eligible'] for r in rows),
              truly_mixed=sum(r['eligible'] and r['geometry']!=r['relation'] for r in rows),
              promote=totals['mix']>=totals['base']+3 and totals['mix']>=totals['same']+2,
              cases=sha(out/'cases.csv'),new_plus_rollouts=0)
    write(out/'verified.json',info)
    print(info,flush=True)


if __name__=='__main__':
    if sys.argv[1]=='report':
        report(Path(sys.argv[2]))
    else:
        run(int(sys.argv[1]),Path(sys.argv[2]))
