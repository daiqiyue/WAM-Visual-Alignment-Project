"""Fit clean object-relative grasp trajectories and test their physical execution."""
import json
import os
import sys
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from research_week_20261204.acquisition_release.detector import rows,sha,dump_rows
from research_week_20261204.acquisition_release.replay import event
from v318_original_grasp_events import labels
from v149_background_contact_replay.replay import Trace,touching
from v150_clean_demo_physics.range_h5 import RangeFile
from simulator_logging import prepare_simulator_logging

HERE=Path(__file__).resolve().parent
W=HERE.parent
H=48
ARMS=('expert','truth','position_prior','memory','dino')

def read(path):return json.loads(Path(path).read_bytes())

def main(task,root):
    audit=read(HERE/'controller_7556281/verified.json')['metrics']
    assert audit['warm_reseat']['n']==30 and audit['warm_reseat']['acquired']>audit['cold']['acquired']
    assert audit['warm_reseat']['mean_error_cm']['8'] < audit['cold']['mean_error_cm']['8']
    out=root/f'task_{task}';out.mkdir()
    p=labels.checked();spec=p['tasks'][str(task)]
    src=W/'contact_pose_reference'/f'CPU_7550588_t{task}'
    assert sha(src/'labels.json')==read(src/'completed.json')['labels']
    data=read(src/'labels.json')
    visual=W/'local_grasp_likelihood/GPU_7549991'
    assert sha(visual/'cases.csv')==read(visual/'completed.json')['cases_sha256']
    predictions={(int(r['case']),r['model']):np.array([float(r['pred_'+v]) for v in 'xyz']) for r in rows(visual/'cases.csv') if int(r['task'])==task}
    srcmap={r['episode']:r for r in spec['records']}
    sys.path.insert(0,str(labels.probe.mine.VENDOR));os.environ['LIBERO_CONFIG_PATH']=str(labels.ROOT/'phase1/configs/libero')
    prepare_simulator_logging(out)
    from libero.libero.envs.env_wrapper import ControlEnv
    from robosuite.utils.transform_utils import quat2axisangle
    def pose(obs):
        return np.r_[obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat'].copy()),obs['robot0_gripper_qpos']]
    old=HERE/'CPU_7556055'/f'task_{task}'
    assert sha(old/'bank.npz')==read(old/'verified.json')['bank']
    with np.load(old/'bank.npz',allow_pickle=False) as src_bank:
        bank=[dict(e=int(e),point=p,poses=v,cmd=c) for e,p,v,c in zip(src_bank['episode'],src_bank['point'],src_bank['poses'],src_bank['command'],strict=True)]
    validation=[]
    with RangeFile(spec['url'],byte_limit=256*1024**2) as stream,h5py.File(stream,'r') as raw:
        for r in data:
            e=r['episode'];rec=srcmap[e];assert r['split']==rec['split']
            if r['split']=='train':continue
            demo=raw['data'][rec['raw_demo']];f=r['frame']
            commands=demo['actions'][:]
            assert sha(labels.ROOT/rec['source_input'])==rec['source_input_sha256']
            with np.load(labels.ROOT/rec['source_input']) as proof:
                np.testing.assert_array_equal(commands[proof['raw_frames']],proof['expert_actions'])
            poses=np.c_[demo['obs/ee_states'][:],demo['obs/gripper_states'][:]]
            np.testing.assert_allclose(poses[f,:3],r['now'],atol=1e-6)
            assert f==r['contact']-16
            if f+1+H>len(commands):
                raise ValueError('validation horizon not available')
            entry=dict(e=e,point=np.asarray(r['object_now']),poses=poses[f:f+H],cmd=commands[f+1:f+H+1])
            assert r['split']=='validation'
            xml=demo.attrs['model_file'];xml=xml.decode() if isinstance(xml,bytes) else xml
            validation.append((r,entry,xml,demo['states'][f+1],demo['states'][0],commands[:f+1]))
        fetched=stream.downloaded
    assert {b['e'] for b in bank}.isdisjoint(r['episode'] for r,*_ in validation)
    target_src=read(W.parent/'v320_contact_lead_visual_probe/plan.json')['tasks'][str(task)]
    target,={r['target'] for r in target_src['samples'] if r['split']=='train'}
    env=ControlEnv(spec['bddl'],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
    env.seed(7);env.reset();rr=[]
    try:
        for r,expert,xml,state,initial,prefix in validation:
            for arm in ARMS:
                env.reset_from_xml_string(labels.probe.relocated(xml,(labels.probe.mine.VENDOR/'libero/libero').resolve()))
                env.set_init_state(initial)
                for a in prefix:env.step(a.tolist())
                obs=env.set_init_state(state);env.robots[0].controller.update(force=True)
                now=pose(obs)
                assert labels.qualified(now,expert['poses'][0],spec['limits'])
                trace=Trace(env);ix=trace.names.index(target)
                actual=env.sim.data.body_xpos[trace.bodies[ix]].copy()
                np.testing.assert_allclose(actual,expert['point'],rtol=0,atol=1e-8)
                estimate=actual if arm in ('expert','truth') else predictions[r['episode'],arm]
                def distance(b):
                    xyz=(b['poses'][0,:3]-b['point'])-(now[:3]-estimate)
                    rot=Rotation.from_rotvec(b['poses'][0,3:6])*Rotation.from_rotvec(now[3:6]).inv()
                    return np.dot(xyz,xyz)+(.10*rot.magnitude())**2
                source=expert if arm=='expert' else min(bank,key=distance)
                codes=[];points=[];clipped=0;success=False
                for k in range(H+1):
                    d=env.sim.data
                    pairs=[(d.contact[i].geom1,d.contact[i].geom2) for i in range(d.ncon)]
                    codes.append(touching(pairs,*trace.finger_geoms,[trace.targets[ix]])[0])
                    points.append(d.body_xpos[trace.bodies[ix]].copy())
                    if k==H or success:break
                    if k%8==0 and arm!='expert':
                        now=pose(obs);ref=source['poses'][k]
                        delta=ref[:3]+estimate-source['point']-now[:3]
                        angles=(Rotation.from_rotvec(ref[3:6])*Rotation.from_rotvec(now[3:6]).inv()).as_rotvec()
                        correction=np.clip(.25*np.r_[delta/.05,angles/.5],-.4,.4)
                    cmd=source['cmd'][k].copy()
                    if arm!='expert':
                        updated=cmd[:6]+correction
                        clipped+=int(np.any(np.abs(updated)>1));cmd[:6]=updated.clip(-1,1)
                    obs,_,done,_=env.step(cmd.tolist());success=bool(done or env.check_success())
                begin,confirmed=event(codes,points)
                rr.append(dict(episode=r['episode'],task=task,arm=arm,source=source['e'],target=target,
                    steps=len(codes)-1,grasp=int(confirmed is not None),contact=begin,confirmed=confirmed,clipped=clipped,
                    target_error_cm=100*np.linalg.norm(estimate-actual)))
    finally:env.close()
    dump_rows(out/'cases.csv',rr)
    (out/'verified.json').write_text(json.dumps(dict(task=task,bank=sha(old/'bank.npz'),train=len(bank),bank_path=str(old/'bank.npz'),
             validation=len(validation),scored=len(rr),cases=sha(out/'cases.csv'),bytes_read=fetched,protocol=sha(HERE/'warm_protocol.md'),implementation=sha(__file__))))
    print(task,len(rr),flush=True)

def report(out):
    rr=[];files={};n=0
    for t in range(10):
        f=out/f'task_{t}';m=read(f/'verified.json');assert sha(m['bank_path'])==m['bank'] and sha(f/'cases.csv')==m['cases']
        rr+=rows(f/'cases.csv');files[m['bank_path']]=m['bank'];n+=m['train']
    assert len(rr)==len({(r['arm'],r['episode']) for r in rr})==350
    scores={a:sum(int(r['grasp']) for r in rr if r['arm']==a) for a in ARMS}
    eligible=scores['expert']>=63 and scores['dino']>=.7*scores['expert'] and scores['dino']>scores['position_prior']
    dump_rows(out/'cases.csv',rr)
    (out/'verified.json').write_text(json.dumps(dict(scores=scores,eligible=eligible,trained_episodes=n,validation_episodes=70,
                                         rows=sha(out/'cases.csv'),assets=files),indent=2))
    print(scores,eligible)
if __name__=='__main__':
    if sys.argv[1]=='report':report(Path(sys.argv[2]))
    else:main(int(sys.argv[1]),Path(sys.argv[2]))
