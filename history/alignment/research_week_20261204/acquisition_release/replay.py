"""Read back declarations using exactly the archived native physics trajectories."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

from .detector import HERE,W,rows,sha,features,probability,decision,clock,summary,dump_rows
from research_week_20261204.causal_approach.gate import OnlineGate, read
from simulator_logging import prepare_simulator_logging
from v149_background_contact_replay.replay import Trace,touching
from v415_visual_recovery_bound import probe as twin


def event(code, xyz):
    both = np.asarray(code)==3
    xyz = np.asarray(xyz)
    hits = []
    for start in np.flatnonzero(both & ~np.r_[False,both[:-1]]):
        if start+3 > len(both) or not both[start:start+3].all():
            continue
        motion = np.flatnonzero(np.linalg.norm(xyz[start:start+25]-xyz[start],axis=1)>=.02)
        if len(motion):
            hits.append((int(start),int(start+max(2,motion[0]))))
    return (None,None) if not hits else (hits[0][0],min(t for _,t in hits))


def run(task,out):
    dest=out/f'task_{task}';dest.mkdir()
    sys.path.insert(0,str(twin.VENDOR))
    os.environ['LIBERO_CONFIG_PATH']=str(twin.ROOT/'alignment/configs/libero_plus')
    prepare_simulator_logging(dest)
    from libero.libero.envs.env_wrapper import ControlEnv
    from robosuite.utils.transform_utils import quat2axisangle
    prior=W/'gate_visual_recovery'
    cases=read(prior/'lock.json')['cases']
    reference={r['case']:r for r in rows(prior/'CPU_7555149/all_trials.csv') if r['arm']=='native'}
    gates=read(W/'causal_approach/stage_7551412/parameters.json')
    assert sha(HERE/'detector.json')==read(HERE/'clean_verified.json')['detector']
    detector=read(HERE/'detector.json'); settings=detector['settings']
    results=[]
    for cid,src in sorted(cases.items()):
        if src['case']['task_index']!=task:continue
        gate=OnlineGate(gates[str(src['gate_task'])])
        assert sha(src['actions'])==src['actions_sha256']
        commands=np.load(src['actions'])
        state=torch.load(src['raw_init'],weights_only=False,map_location='cpu')[src['case']['spec']['init_state_id']]
        assert twin.array_hash(np.asarray(state,dtype=np.float64))==src['raw']
        env=ControlEnv(src['clean_bddl'],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
        try:
            env.seed(7);env.reset();env.set_init_state(state)
            for _ in range(10): obs,_,_,_=env.step([0,0,0,0,0,0,-1])
            np.testing.assert_array_equal(twin.physics(env),np.load(src['initial']))
            trace=Trace(env); ix=trace.names.index(src['target'])
            scene={i for i in range(env.sim.model.ngeom) if not (env.sim.model.geom_id2name(i) or '').startswith(('robot0','gripper0'))}
            # Geoms attached to the robot may be unnamed. Exclude by ancestor too.
            def robot_geom(i):
                body=env.sim.model.geom_bodyid[i]
                while body:
                    if (env.sim.model.body_id2name(body) or '').startswith(('robot0','gripper0')):return True
                    body=env.sim.model.body_parentid[body]
                return False
            scene={i for i in scene if not robot_geom(i)}
            assert not (scene & set.union(*trace.finger_geoms))
            codes=[];positions=[];touch=[];poses=[];scores=[]
            for step in range(len(commands)+1):
                d=env.sim.data
                pairs=[(d.contact[j].geom1,d.contact[j].geom2) for j in range(d.ncon)]
                code,nonrobot=touching(pairs,*trace.finger_geoms,[trace.targets[ix],scene])
                codes.append(code);touch.append(nonrobot);positions.append(d.body_xpos[trace.bodies[ix]].copy())
                if step==len(commands):break
                if step%8==0:
                    pose=np.r_[obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat'].copy()),obs['robot0_gripper_qpos']].astype(np.float32)
                    if step==0:assert twin.array_hash(pose)==read(Path(src['metadata']).parent/'first_input.json')['proprio_sha256']
                    poses.append(pose);gate.advance(pose)
                    scores.append(probability(detector,features(poses)))
                obs,_,done,_=env.step(commands[step].tolist())
                success=bool(env.check_success())
                if step+1<len(commands): assert not (done or success)
            assert int(success)==int(reference[cid]['success']) and (done or success or len(commands)==520)
            start,truth=event(codes,positions)
            assert str(start or '')==reference[cid]['first_stable_start'] and (truth is not None)==bool(int(reference[cid]['stable_ever']))
            ticks=8*np.arange(len(scores))
            for name,level in settings.items():
                t=decision(ticks,np.array(scores),gate.trigger,level) if name=='observed' else clock(ticks,gate.trigger,level)
                empty=None if t is None else bool(t>=8 and np.all(commands[t-8:t,6]>0) and not any(touch[t-2:t+1]))
                results.append(dict(case=cid,task=task,success=int(success),steps=len(commands),onset=gate.trigger,
                    true_start=start,truth=truth,method=name,first=t,empty=None if empty is None else int(empty),
                    finger_scene=None if t is None else touch[t],finger_target=None if t is None else codes[t]))
        finally:env.close()
    assert len(results)==12
    dump_rows(dest/'cases.csv',results)


def report(out):
    rr=[r for task in range(10) for r in rows(out/f'task_{task}/cases.csv')]
    assert len(rr)==len({(r['method'],r['case']) for r in rr})==120
    met={}
    for name in sorted(set(r['method'] for r in rr)):
        part=[r for r in rr if r['method']==name]
        convert=lambda v:int(v) if v else None
        pairs=[(convert(r['first']),convert(r['truth'])) for r in part]
        met[name]=dict(**summary(pairs),never_target=sum(y is None for _,y in pairs),
                empty_at_declaration=sum(r['empty']=='1' for r in part),
                empty_false_declarations=sum(r['empty']=='1' and (not r['truth'] or int(r['first'])<int(r['truth'])) for r in part))
    dump_rows(out/'cases.csv',rr)
    (out/'verified.json').write_text(json.dumps(dict(metrics=met,cases=sha(out/'cases.csv'),detector=sha(HERE/'detector.json')),indent=2))
    print(met)

if __name__=='__main__':
    if sys.argv[1]=='report':report(Path(sys.argv[2]))
    else:run(int(sys.argv[1]),Path(sys.argv[2]))
