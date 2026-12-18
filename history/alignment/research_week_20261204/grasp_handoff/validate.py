import json,os,sys,hashlib,random
from pathlib import Path
import h5py
import numpy as np
from scipy.spatial.transform import Rotation
from research_week_20261204.object_relative_grasp.learn import W,read,sha,dump_rows,rows,labels,RangeFile,Trace,prepare_simulator_logging
from research_week_20261204.scene_registered_demo.run import choose,displacement
from research_week_20261204.scene_visual.export import HERE as VISUAL, PREV
HERE=Path(__file__).resolve().parent
from .model import load_policy,opening,flag
from research_week_20261204.scene_visual.commands import commands

from research_week_20261204.scene_visual.validate import load

def run(t,out):
    dest=out/f'task_{t}';dest.mkdir();prepare_simulator_logging(dest)
    stable=VISUAL/'stable_7558264';assert not read(stable/'verified.json')['eligible_for_development']
    s,train=load(t);gpu,=VISUAL.glob('GPU_*/verified.json');vf=gpu.parent/'validation_predictions.json';assert sha(vf)==read(gpu)['assets'][str(vf)]
    model=load_policy()
    baseline={v['episode']:v for v in (json.loads(x) for x in (stable/f'task_{t}'/'reset.jsonl').read_text().splitlines()) if v['arm']=='dino'}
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
            selected=s['val_ids']
            for e in selected:
                ref=rec[e];assert ref['split']=='validation' and e in m
                g=db['data'][ref['raw_demo']];s0,s1=g['states'][:2];warm=g['actions'][0]
                xml=g.attrs['model_file'];xml=xml.decode() if isinstance(xml,bytes) else xml
                xml=labels.probe.relocated(xml,(labels.probe.mine.VENDOR/'libero/libero').resolve())
                reference_trace=None;registered=None
                arms=('base',)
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
                    points=np.array(predictions[str(e)]['dino'])
                    b=choose(train,start,points)
                    schedule=model['tables'][str(b['e'])]
                    names={ev['target'] for ev in schedule.values()}
                    history={name:[] for name in names};checks=[]
                    sensor=Trace(env)
                    shift=displacement(b['pose'][:,:3],np.vstack([b['pose'][0,:3],b['points']]),np.vstack([start[:3],points]))
                    for k,cmd in enumerate(b['cmd']):
                        sensor.samples.clear();sensor.record(env,None)
                        for name in names:
                            index=sensor.names.index(sensor.subject_bodies[name])
                            history[name].append(sensor.samples[-1][1][index]==3)
                        if k%8==0:
                            now=pose(obs)
                            deployed=commands(b,shift,now,k)
                            deployed[:,6]=np.where(deployed[:,6]<.5,1,-1)
                            ev=schedule.get(str(k))
                            if ev and ev['eligible']:
                                h=history[ev['target']]
                                held=lambda xs:any(all(xs[i:i+3]) for i in range(len(xs)-2))
                                earlier=h[max(0,ev['contact']-16):]
                                checks.append(dict(step=k,target=ev['target'],contact=ev['contact'],
                                    observed=opening(now),donor=ev['donor_open'],threshold=.5*(model['floor']+ev['donor_open']),
                                    narrow=flag(ev,model['floor'],now),recent=held(h[-8:]),ever=held(earlier),
                                    first_contact=next((i+max(0,ev['contact']-16) for i in range(len(earlier)-2) if all(earlier[i:i+3])),None)))
                        value=deployed[k%8]
                        actions.append(value.copy())
                        obs,_,done,_=env.step(value.tolist());success=bool(env.check_success())
                        if done or success:break
                    actions=np.stack(actions)
                    signature=hashlib.sha256(actions.tobytes()).hexdigest()
                    if arm=='base':
                        gold=baseline[e]
                        assert [registered,signature,b['e'],k+1,int(success)]==[gold[key] for key in ('start_hashes','commands','source','executed','success')],(t,e)
                    with (dest/'audit.jsonl').open('a') as log:
                        log.write(json.dumps(dict(episode=e,arm=arm,source=b['e'],executed=k+1,success=int(success),commands=signature,initial=registered,checks=checks,missing=[g for g in sensor.goals if not env.env._eval_predicate(g)]))+'\n')
                    result.append(dict(task=t,episode=e,arm=arm,source=b['e'],executed=k+1,whole_task=int(success)))
    finally:
        if env is not None:env.close()
    dump_rows(dest/'cases.csv',result)
if __name__=='__main__':run(int(sys.argv[1]),Path(sys.argv[2]))
