"""Measure original-action replay drift versus recorded future states at fixed clean starts."""
import sys,os,json
from pathlib import Path
import h5py
import numpy as np
from scipy.spatial.transform import Rotation
from .learn import HERE,W,read,rows,sha,dump_rows,labels,RangeFile,Trace,touching,event,prepare_simulator_logging

def run(task,out):
    dest=out/f'task_{task}';dest.mkdir()
    spec=labels.checked()['tasks'][str(task)]
    source=W/'contact_pose_reference'/f'CPU_7550588_t{task}'
    records=read(source/'labels.json')
    # Compare both indexing conventions only on the first three training examples.
    fit=sorted((r for r in records if r['split']=='train'),key=lambda r:r['episode'])[:3]
    va=[r for r in records if r['split']=='validation']
    by_id={r['episode']:r for r in spec['records']}
    tgt,={r['target'] for r in read(W.parent/'v320_contact_lead_visual_probe/plan.json')['tasks'][str(task)]['samples'] if r['split']=='train'}
    sys.path.insert(0,str(labels.probe.mine.VENDOR));os.environ['LIBERO_CONFIG_PATH']=str(labels.ROOT/'phase1/configs/libero')
    prepare_simulator_logging(dest)
    from libero.libero.envs.env_wrapper import ControlEnv
    from robosuite.utils.transform_utils import quat2axisangle
    def hand(obs):
        return np.r_[obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat'].copy()),obs['robot0_gripper_qpos']]
    env=ControlEnv(spec['bddl'],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
    env.seed(7);env.reset();rr=[]
    try:
        with RangeFile(spec['url'],byte_limit=192*1024**2) as f,h5py.File(f,'r') as raw:
            for r in fit+va:
                e=r['episode'];grp=raw['data'][by_id[e]['raw_demo']];k=int(r['frame'])
                xml=grp.attrs['model_file'];xml=xml.decode() if isinstance(xml,bytes) else xml
                xml=labels.probe.relocated(xml,(labels.probe.mine.VENDOR/'libero/libero').resolve())
                states=grp['states'][k+1:k+50];action=grp['actions'][k:k+49]
                xyz=grp['obs/ee_states'][k:k+49]
                for mode in (('recorded','plus_one','zero_offset') if r['split']=='train' else ('recorded','plus_one')):
                    env.reset_from_xml_string(xml);obs=env.set_init_state(states[0]);trace=Trace(env);ix=trace.names.index(tgt)
                    codes=[];pts=[];errors=[]
                    for t in range(49):
                        if mode=='recorded' and t>0:obs=env.set_init_state(states[t])
                        d=env.sim.data;pp=[(d.contact[i].geom1,d.contact[i].geom2) for i in range(d.ncon)]
                        codes.append(touching(pp,*trace.finger_geoms,[trace.targets[ix]])[0]);pts.append(d.body_xpos[trace.bodies[ix]].copy())
                        errors.append(100*np.linalg.norm(hand(obs)[:3]-xyz[t,:3]))
                        if mode!='recorded' and t<48:
                            obs,_,done,_=env.step(action[t+int(mode=='plus_one')].tolist())
                            if done:break
                    _,ct=event(codes,pts)
                    rr.append(dict(episode=e,split=r['split'],task=task,mode=mode,frames=len(codes),grasp=int(ct is not None),
                                   **{f'hand_cm_{t}':errors[t] if t<len(errors) else '' for t in (0,1,8,16,24,32,48)}))
    finally:env.close()
    dump_rows(dest/'cases.csv',rr)

def report(out):
    records=[r for t in range(10) for r in rows(out/f'task_{t}/cases.csv')]
    dump_rows(out/'cases.csv',records);res={}
    for split in ('train','validation'):
        res[split]={}
        for m in ('recorded','plus_one','zero_offset'):
            part=[r for r in records if r['mode']==m and r['split']==split]
            if not part:continue
            res[split][m]=dict(n=len(part),grasp=sum(int(r['grasp']) for r in part),mean_cm={t:float(np.mean([float(r[f'hand_cm_{t}']) for r in part if r[f'hand_cm_{t}']])) for t in (0,1,8,16,24,32,48)})
    (out/'verified.json').write_text(json.dumps(dict(metrics=res,cases=sha(out/'cases.csv')),indent=2))
    print(res)
if __name__=='__main__':
    if sys.argv[1]=='report':report(Path(sys.argv[2]))
    else:run(int(sys.argv[1]),Path(sys.argv[2]))
