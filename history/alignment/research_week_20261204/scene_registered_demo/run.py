import os,sys,json
from pathlib import Path
import h5py
import numpy as np
from scipy.spatial.transform import Rotation
from research_week_20261204.object_relative_grasp.learn import W,read,sha,dump_rows,labels,RangeFile,Trace,prepare_simulator_logging

HERE=Path(__file__).resolve().parent
ARMS=('expert','mean','first_dino','true_layout')
def choose(train,start,points):
    def distance(b):
        delta=(points-start[:3])-(b['points']-b['pose'][0,:3])
        rot=(Rotation.from_rotvec(start[3:6])*Rotation.from_rotvec(b['pose'][0,3:6]).inv()).magnitude()
        return np.mean(np.sum(delta**2,axis=1))+(.1*rot)**2
    return min(train,key=distance)

def displacement(path,original,observed):
    d=np.sum((path[:,None,:2]-original[None,:,:2])**2,axis=-1)
    w=(d+.01**2)**-1.5
    return (w/w.sum(axis=1,keepdims=True))@(observed-original)

def run(task,out):
    dest=out/f'task_{task}';dest.mkdir()
    spec=labels.checked()['tasks'][str(task)]
    records={r['episode']:r for r in spec['records']}
    sample=read(W/'contact_pose_reference'/f'CPU_7550588_t{task}'/'labels.json')
    pred=read(W/'initial_visual_grasp/GPU_7556609/validation_predictions.json')
    first,={r['target'] for r in read(W.parent/'v320_contact_lead_visual_probe/plan.json')['tasks'][str(task)]['samples'] if r['split']=='train'}
    sys.path.insert(0,str(labels.probe.mine.VENDOR));os.environ['LIBERO_CONFIG_PATH']=str(labels.ROOT/'phase1/configs/libero')
    prepare_simulator_logging(dest)
    from libero.libero.envs.env_wrapper import ControlEnv
    from robosuite.utils.transform_utils import quat2axisangle
    def pose(obs):
        return np.r_[obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat'].copy()),obs['robot0_gripper_qpos']]
    env=ControlEnv(spec['bddl'],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
    env.seed(7);env.reset();train=[];val=[];rows=[]
    try:
        with RangeFile(spec['url'],byte_limit=384*1024**2) as stream,h5py.File(stream,'r') as db:
            for s in sample:
                e=s['episode'];ref=records[e];assert ref['split']==s['split']
                g=db['data'][ref['raw_demo']];raw=g['actions'][:];poses=np.c_[g['obs/ee_states'][:],g['obs/gripper_states'][:]][:len(raw)-1]
                with np.load(labels.ROOT/ref['source_input']) as proof:
                    assert sha(labels.ROOT/ref['source_input'])==ref['source_input_sha256']
                    np.testing.assert_array_equal(raw[proof['raw_frames']],proof['expert_actions'])
                xml=g.attrs['model_file'];xml=xml.decode() if isinstance(xml,bytes) else xml
                xml=labels.probe.relocated(xml,(labels.probe.mine.VENDOR/'libero/libero').resolve())
                s0,s1=g['states'][:2];env.reset_from_xml_string(xml);obs=env.set_init_state(s1)
                assert labels.qualified(pose(obs),poses[0],spec['limits']) and len(raw)-1==len(poses)
                goals=Trace(env).goals;names=sorted({arg for g in goals for arg in g[1:]})
                points=np.stack([env.env.object_states_dict[a].get_geom_state()['pos'].copy() for a in names])
                example=dict(e=e,points=points,names=names,cmd=raw[1:],pose=poses,goals=goals)
                if ref['split']=='train':train.append(example)
                else:
                    assert ref['split']=='validation';val.append((example,xml,s0,s1,raw[0]))
        assert all(b['names']==names and b['goals']==goals for b in train+[v[0] for v in val])
        assert not set(b['e'] for b in train)&set(v[0]['e'] for v in val)
        mean=np.mean([b['points'] for b in train],axis=0);ix=names.index(first)
        first_pred,=[p for p in goals if p[0].lower() in ('in','on') and p[1]==first]
        for expert,xml,s0,s1,warm in val:
            for arm in ARMS:
                env.reset_from_xml_string(xml);env.set_init_state(s0);env.step(warm.tolist());obs=env.set_init_state(s1)
                env.robots[0].controller.update(force=True);start=pose(obs)
                points=(expert['points'] if arm in ('expert','true_layout') else mean).copy()
                if arm=='first_dino':
                    assert pred[str(expert['e'])]['task']==task
                    points[ix]=pred[str(expert['e'])]['dino']
                b=expert if arm=='expert' else choose(train,start,points)
                xyz=b['pose'][:,:3]
                shift=displacement(xyz,np.vstack([b['pose'][0,:3],b['points']]),np.vstack([start[:3],points]))
                placed=False;success=False
                for k,cmd in enumerate(b['cmd']):
                    value=cmd.copy()
                    if arm!='expert':
                        if k%8==0:
                            now=pose(obs);reference=b['pose'][k]
                            rot=(Rotation.from_rotvec(reference[3:6])*Rotation.from_rotvec(now[3:6]).inv()).as_rotvec()
                            correction=np.clip(.25*np.r_[(reference[:3]+shift[k]-now[:3])/.05,rot/.5],-.4,.4)
                        value[:6]=np.clip(value[:6]+correction,-1,1)
                    obs,_,done,_=env.step(value.tolist());placed|=bool(env.env._eval_predicate(first_pred));success=bool(env.check_success())
                    if done or success:break
                end={' '.join(p):bool(env.env._eval_predicate(p)) for p in goals}
                assert success==all(end.values())
                rows.append(dict(task=task,episode=expert['e'],arm=arm,source=b['e'],total_steps=k+1,source_steps=len(b['cmd']),
                                 success=int(success),first_placement_ever=int(placed),first_placement_final=int(end[' '.join(first_pred)]),
                                 goals=json.dumps(end),landmarks=' | '.join(names)))
    finally:env.close()
    dump_rows(dest/'cases.csv',rows)
    (dest/'verified.json').write_text(json.dumps(dict(train_ids=[b['e'] for b in train],val_ids=[v[0]['e'] for v in val],rows=sha(dest/'cases.csv'),
        code=sha(__file__),protocol=sha(HERE/'protocol.md'))))
if __name__=='__main__':run(int(sys.argv[1]),Path(sys.argv[2]))
