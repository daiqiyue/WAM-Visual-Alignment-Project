"""Rank by relative task geometry and simulate only unobserved clean transfers."""
import csv
import json
import os
from pathlib import Path
import random
import re
import sys

import h5py
import numpy as np

from research_week_20261204.scene_visual.validate import RangeFile, labels, load, prepare_simulator_logging
from .clean import VISUAL, rollout, signature
from .selection import HERE, read, sha

ARMS = ('source_only', 'relation')


def placement_roles(bddl, names):
    text = Path(bddl).read_text()
    goal = text[text.index('(:goal'):]
    pairs = re.findall(r'\((?:In|On)\s+([^\s()]+)\s+([^\s()]+)\)',goal,re.IGNORECASE)
    assert pairs
    return [(names.index(a),names.index(b)) for a,b in pairs]


def compare_roles(library, points, base_scores, pairs):
    candidates = []
    src, dst = np.asarray(pairs).T
    for b in library:
        shift = points[:, :2] - b['points'][:, :2]
        obj = shift[src]
        target = shift[dst]
        geometry = base_scores[b['e']]
        candidates.append(dict(source=b['e'], geometry=geometry,
            source_only=geometry+float(np.square(obj).sum(1).mean()),
            relation=geometry+float(np.square(obj-target).sum(1).mean()),
            receiver_displacement_cm=float(100*np.sqrt(np.square(target).sum(1).mean()))))
    return candidates


def run(t, out, clean, risk):
    assert all(sha(p)==h for p,h in read(HERE/'relation_lock.json').items())
    dest = out/f'task_{t}'
    dest.mkdir()
    prepare_simulator_logging(dest)
    split, library = load(t)
    donors = {b['e']:b for b in library}
    spec = labels.checked()['tasks'][str(t)]
    raw = {r['episode']:r for r in spec['records']}
    roles = placement_roles(spec['bddl'],split['names'])
    fp = VISUAL/'GPU_7557977/validation_predictions.json'
    assert sha(fp)==read(fp.parent/'verified.json')['assets'][str(fp)]
    observed = read(fp)
    point_trial_path = clean/f'task_{t}/trials.jsonl'
    primary_proof = read(clean/'verified.json')
    assert sha(point_trial_path)==primary_proof['raw_evidence'][str(point_trial_path.relative_to(HERE.parents[2]))]
    sources = [point_trial_path, risk/f'task_{t}/trials.jsonl']
    past = {}
    geometry = {}
    for path in sources:
        for line in path.read_text().splitlines():
            r = json.loads(line)
            e, b = r['episode'], r['source']
            row = dict(initial=r['initial'],source=b,commands=r['commands'],
                       executed=r.get('executed',r.get('steps')),success=r['success'])
            by_donor = past.setdefault(e,{})
            assert by_donor.setdefault(b,row)==row
            if r['arm']=='geometry':
                assert e not in geometry
                geometry[e]=b

    sys.path.insert(0,str(labels.probe.mine.VENDOR))
    os.environ['LIBERO_CONFIG_PATH']=str(labels.ROOT/'phase1/configs/libero')
    from libero.libero.envs.env_wrapper import ControlEnv
    from robosuite.utils.transform_utils import quat2axisangle

    def pose(obs):
        return np.r_[obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat'].copy()),obs['robot0_gripper_qpos']]

    with RangeFile(spec['url'],byte_limit=384*1024**2) as stream,h5py.File(stream,'r') as db:
        for e in split['val_ids']:
            assert raw[e]['split']=='validation' and e not in donors and observed[str(e)]['task']==t
            score_path = clean/f'task_{t}/episode_{e}_scores.json'
            assert sha(score_path)==primary_proof['raw_evidence'][str(score_path.relative_to(HERE.parents[2]))]
            gs = {r['donor']:r['scores']['geometry'] for r in read(score_path)}
            assert min(gs,key=gs.get)==geometry[e]
            points = np.asarray(observed[str(e)]['dino'])
            choices = compare_roles(library, points, gs, roles)
            (dest/f'episode_{e}_scores.json').write_text(json.dumps(choices))
            gold = past[e][geometry[e]]
            cache = past[e]
            for a in ARMS:
                b = min(choices,key=lambda c:c[a])['source']
                if b in cache:
                    result = cache[b]
                    reused = True
                else:
                    demo = db['data'][raw[e]['raw_demo']]
                    xml = demo.attrs['model_file']
                    if isinstance(xml,bytes):
                        xml = xml.decode()
                    xml = labels.probe.relocated(xml,(labels.probe.mine.VENDOR/'libero/libero').resolve())
                    start0,start1 = demo['states'][:2]
                    random.seed(7)
                    np.random.seed(7)
                    env = ControlEnv(spec['bddl'],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
                    try:
                        env.seed(7)
                        env.reset()
                        env.reset_from_xml_string(xml)
                        env.set_init_state(start0)
                        env.step(demo['actions'][0].tolist())
                        obs=env.set_init_state(start1)
                        robot=env.robots[0]
                        robot.controller.update(force=True)
                        start=pose(obs)
                        d=env.sim.data
                        initial=list(map(signature,(env.sim.get_state().flatten(),d.ctrl,d.qacc_warmstart,
                            start,robot.controller.goal_pos,robot.controller.goal_ori,robot.gripper.current_action)))
                        assert initial==gold['initial']
                        result=dict(initial=initial,**rollout(env,obs,pose,donors[b],start,points))
                        cache[b]=result
                    finally:
                        env.close()
                    reused=False
                assert result['initial']==gold['initial']
                with (dest/'trials.jsonl').open('a') as f:
                    row=dict(episode=e,task=t,arm=a,reused=reused,base=gold['success'],base_donor=geometry[e],**result)
                    f.write(json.dumps(row)+'\n')
    print('verified scene relation test',t,flush=True)


def report(out):
    paired = {}
    for t in range(10):
        for line in (out/f'task_{t}/trials.jsonl').read_text().splitlines():
            row=json.loads(line)
            pair=paired.setdefault(row['episode'],{})
            assert row['arm'] not in pair
            pair[row['arm']]=row
    assert len(paired)==70
    output=[]
    for e, pair in sorted(paired.items()):
        s,r=[pair[a] for a in ARMS]
        assert (s['initial'],s['base'],s['base_donor'])==(r['initial'],r['base'],r['base_donor'])
        if s['source']==r['source']:
            assert s['commands']==r['commands'] and s['success']==r['success']
        p=r['base']
        output.append(dict(episode=e,task=r['task'],base=p,source_only=s['success'],relation=r['success'],
                           original_donor=r['base_donor'],source_donor=s['source'],relation_donor=r['source'],
                           source_new=int(not s['reused']),relation_new=int(not r['reused'])))
    summary={a:sum(r[a] for r in output) for a in ('base',*ARMS)}
    assert summary['base']==53
    result=dict(success=summary,n=70,
        donor_disagreements=sum(r['source_donor']!=r['relation_donor'] for r in output),
        new_simulations={a:sum(r[a+'_new'] for r in output) for a in ('source','relation')},
        wins={a:[r['episode'] for r in output if r[a]>r['base']] for a in ARMS},
        losses={a:[r['episode'] for r in output if r[a]<r['base']] for a in ARMS},
        eligible_for_development=summary['relation']>=56 and summary['relation']>summary['source_only'])
    with (out/'paired_cases.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    (out/'verified.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result,flush=True)


if __name__=='__main__':
    if sys.argv[1]=='report':
        report(Path(sys.argv[2]))
    else:
        run(int(sys.argv[1]),*(Path(p) for p in sys.argv[2:]))
