import json,os,sys,hashlib,random
from pathlib import Path
import h5py
import numpy as np
from scipy.spatial.transform import Rotation
from research_week_20261204.object_relative_grasp.learn import W,read,sha,dump_rows,rows,labels,RangeFile,Trace,prepare_simulator_logging
from research_week_20261204.scene_registered_demo.run import choose,displacement
from .export import HERE,PREV
from .commands import commands

def load(t):
    banks,=HERE.glob('bank_*/verified.json');p=banks.parent/f'task_{t}'/'library.npz'
    s=read(p.parent/'verified.json');assert sha(p)==s['bank']
    with np.load(p) as v:
        return s,[dict(e=e,pose=v[f'e{e}_pose'],cmd=v[f'e{e}_cmd'],points=v[f'e{e}_points']) for e in s['train_ids']]

def run(t,out):
    dest=out/f'task_{t}';dest.mkdir();prepare_simulator_logging(dest)
    s,train=load(t);gpu,=HERE.glob('GPU_*/verified.json');vf=gpu.parent/'validation_predictions.json';assert sha(vf)==read(gpu)['assets'][str(vf)]
    predictions=read(vf);m={int(v['episode']):v for v in rows(PREV/'cases.csv') if int(v['task'])==t and v['arm']=='mean'}
    spec=labels.checked()['tasks'][str(t)];rec={r['episode']:r for r in spec['records']}
    sys.path.insert(0,str(labels.probe.mine.VENDOR));os.environ['LIBERO_CONFIG_PATH']=str(labels.ROOT/'phase1/configs/libero')
    from libero.libero.envs.env_wrapper import ControlEnv
    from robosuite.utils.transform_utils import quat2axisangle
    def pose(obs):
        return np.r_[obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat'].copy()),obs['robot0_gripper_qpos']]
    result=[];env=None
    try:
        with RangeFile(spec['url'],byte_limit=384*1024**2) as stream,h5py.File(stream,'r') as db:
            selected=s['val_ids'][:2] if os.environ.get('PLACEMENT_RESET_TEST') else s['val_ids']
            for e in selected:
                ref=rec[e];assert ref['split']=='validation' and e in m
                g=db['data'][ref['raw_demo']];s0,s1=g['states'][:2];warm=g['actions'][0]
                xml=g.attrs['model_file'];xml=xml.decode() if isinstance(xml,bytes) else xml
                xml=labels.probe.relocated(xml,(labels.probe.mine.VENDOR/'libero/libero').resolve())
                reference_trace=None;registered=None
                arms=('mean','repeat_mean') if os.environ.get('PLACEMENT_RESET_TEST') else ('mean','dino','shuffled','repeat_mean')
                for arm in arms:
                    if env is not None:env.close()
                    random.seed(7);np.random.seed(7)
                    env=ControlEnv(spec['bddl'],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
                    env.seed(7);env.reset()
                    env.reset_from_xml_string(xml);env.set_init_state(s0);env.step(warm.tolist());obs=env.set_init_state(s1)
                    env.robots[0].controller.update(force=True);start=pose(obs)
                    assert predictions[str(e)]['task']==t
                    d=env.sim.data
                    ctrl=env.robots[0].controller
                    arrays=[env.sim.get_state().flatten(),d.ctrl,d.qacc_warmstart,start,ctrl.goal_pos,ctrl.goal_ori,env.robots[0].gripper.current_action]
                    initial=[hashlib.sha256(np.asarray(x).tobytes()).hexdigest() for x in arrays]
                    if registered is None:registered=initial
                    else:assert initial==registered,(e,arm,initial,registered)
                    actions=[]
                    points=np.array(predictions[str(e)]['mean' if arm=='repeat_mean' else arm]);b=choose(train,start,points)
                    shift=displacement(b['pose'][:,:3],np.vstack([b['pose'][0,:3],b['points']]),np.vstack([start[:3],points]))
                    for k,cmd in enumerate(b['cmd']):
                        value=cmd.copy()
                        if k%8==0:
                            now=pose(obs);target=b['pose'][k]
                            deployed=commands(b,shift,now,k)
                            deployed[:,6]=np.where(deployed[:,6]<.5,1,-1)
                            rot=(Rotation.from_rotvec(target[3:6])*Rotation.from_rotvec(now[3:6]).inv()).as_rotvec()
                            correction=np.clip(.25*np.r_[(target[:3]+shift[k]-now[:3])/.05,rot/.5],-.4,.4)
                        value[:6]=np.clip(value[:6]+correction,-1,1)
                        np.testing.assert_array_equal(deployed[k%8],value)
                        actions.append(value.copy())
                        obs,_,done,_=env.step(value.tolist());success=bool(env.check_success())
                        if done or success:break
                    actions=np.stack(actions)
                    if arm in ('mean','repeat_mean'):
                        if arm=='mean':reference_trace=(actions.copy(),success)
                        else:
                            np.testing.assert_array_equal(actions,reference_trace[0],err_msg=f'task {t} episode {e} repeat')
                            assert success==reference_trace[1]
                    with (dest/'reset.jsonl').open('a') as log:
                        log.write(json.dumps(dict(episode=e,arm=arm,source=b['e'],executed=k+1,success=int(success),
                            old_mean_source=int(m[e]['source']),old_mean_steps=int(m[e]['total_steps']),old_mean_success=int(m[e]['success']),
                            start_hashes=initial,commands=hashlib.sha256(actions.tobytes()).hexdigest()))+'\n')
                    if arm=='repeat_mean':continue
                    result.append(dict(task=t,episode=e,arm=arm,source=b['e'],executed=k+1,whole_task=int(success)))
    finally:
        if env is not None:env.close()
    dump_rows(dest/'cases.csv',result)
if __name__=='__main__':run(int(sys.argv[1]),Path(sys.argv[2]))
