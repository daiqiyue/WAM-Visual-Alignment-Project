"""Test physical sensitivity to object location from the start of original clean episodes."""
import json,os,sys
from pathlib import Path
import h5py
import numpy as np
from scipy.spatial.transform import Rotation
from research_week_20261204.object_relative_grasp.learn import (W,read,sha,dump_rows,rows,
    labels,RangeFile,Trace,touching,event,prepare_simulator_logging)

HERE=Path(__file__).resolve().parent

def run(task,out):
    dest=out/f'task_{task}';dest.mkdir()
    src=W/'initial_object_approach/CPU_7556508'
    assert read(src/'verified.json')['eligible']
    trained,=HERE.glob('GPU_*/verified.json');receipt=read(trained);pred_file=trained.parent/'validation_predictions.json'
    assert sha(pred_file)==receipt['predictions'] and receipt['lock']==sha(HERE/'protocol.md')
    estimates=read(pred_file)
    spec=labels.checked()['tasks'][str(task)]
    rec={r['episode']:r for r in spec['records']}
    times=read(W/'contact_pose_reference'/f'CPU_7550588_t{task}'/'labels.json')
    goal,={r['target'] for r in read(W.parent/'v320_contact_lead_visual_probe/plan.json')['tasks'][str(task)]['samples'] if r['split']=='train'}
    sys.path.insert(0,str(labels.probe.mine.VENDOR));os.environ['LIBERO_CONFIG_PATH']=str(labels.ROOT/'phase1/configs/libero')
    prepare_simulator_logging(dest)
    from libero.libero.envs.env_wrapper import ControlEnv
    from robosuite.utils.transform_utils import quat2axisangle
    def proprio(obs):
        return np.r_[obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat'].copy()),obs['robot0_gripper_qpos']]
    env=ControlEnv(spec['bddl'],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
    env.seed(7);env.reset();bank=[];val=[];table=[]
    saved=src/f'task_{task}'/'library.npz'
    assert sha(saved)==read(saved.parent/'verified.json')['bank']
    with np.load(saved,allow_pickle=False) as store:
        for k in store.files:
            if not k.endswith('_point'):continue
            key=k.split('_')[0]
            bank.append(dict(e=int(key[1:]),point=store[k],pose=store[key+'_pose'],cmd=store[key+'_cmd'],contact=int(store[key+'_contact'])))
    try:
        with RangeFile(spec['url'],byte_limit=384*1024**2) as stream,h5py.File(stream,'r') as db:
            for r in times:
                e=r['episode'];source=rec[e];assert r['split']==source['split']
                if r['split']=='train':continue
                g=db['data'][source['raw_demo']];cmd=g['actions'][:];poses=np.c_[g['obs/ee_states'][:],g['obs/gripper_states'][:]]
                with np.load(labels.ROOT/source['source_input']) as proof:
                    assert sha(labels.ROOT/source['source_input'])==source['source_input_sha256']
                    np.testing.assert_array_equal(cmd[proof['raw_frames']],proof['expert_actions'])
                xml=g.attrs['model_file'];xml=xml.decode() if isinstance(xml,bytes) else xml
                xml=labels.probe.relocated(xml,(labels.probe.mine.VENDOR/'libero/libero').resolve())
                s0,s1=g['states'][:2];env.reset_from_xml_string(xml);obs=env.set_init_state(s1)
                assert labels.qualified(proprio(obs),poses[0],spec['limits'])
                trace=Trace(env);ix=trace.names.index(goal)
                point=env.sim.data.body_xpos[trace.bodies[ix]].copy()
                stop=r['contact']+32;assert 0<stop<len(cmd)
                entry=dict(e=e,contact=r['contact'],cmd=cmd[1:1+stop],pose=poses[:stop],point=point)
                assert r['split']=='validation'
                val.append((entry,xml,s0,s1,cmd[0]))
        assert set(b['e'] for b in bank).isdisjoint(s['e'] for s,*_ in val)
        for expert,xml,s0,s1,first in val:
            for arm in ('dino','memory','dino_shuffled'):
                env.reset_from_xml_string(xml);env.set_init_state(s0);env.step(first.tolist())
                obs=env.set_init_state(s1);env.robots[0].controller.update(force=True)
                start=proprio(obs);trace=Trace(env);ix=trace.names.index(goal);target=env.sim.data.body_xpos[trace.bodies[ix]].copy()
                np.testing.assert_array_equal(target,expert['point'])
                assert estimates[str(expert['e'])]['task']==task
                estimate=np.asarray(estimates[str(expert['e'])][arm])
                def distance(b):
                    relative=(start[:3]-estimate)-(b['pose'][0,:3]-b['point'])
                    rot=(Rotation.from_rotvec(start[3:6])*Rotation.from_rotvec(b['pose'][0,3:6]).inv()).magnitude()
                    return relative@relative+(.10*rot)**2
                source=min(bank,key=distance)
                observations=[];pos=[];ended=False
                for k in range(len(source['cmd'])+1):
                    data=env.sim.data;pairs=[(data.contact[j].geom1,data.contact[j].geom2) for j in range(data.ncon)]
                    observations.append(touching(pairs,*trace.finger_geoms,[trace.targets[ix]])[0]);pos.append(data.body_xpos[trace.bodies[ix]].copy())
                    if k==len(source['cmd']) or ended:break
                    cmd=source['cmd'][k].copy()
                    if arm!='expert':
                        if k%8==0:
                            now=proprio(obs);rp=source['pose'][k];fraction=min(1,k/source['contact'])
                            shift=(1-fraction)*(start[:3]-source['pose'][0,:3])+fraction*(estimate-source['point'])
                            delta=rp[:3]+shift-now[:3]
                            rot=(Rotation.from_rotvec(rp[3:6])*Rotation.from_rotvec(now[3:6]).inv()).as_rotvec()
                            correction=np.clip(.25*np.r_[delta/.05,rot/.5],-.4,.4)
                        cmd[:6]=np.clip(cmd[:6]+correction,-1,1)
                    obs,_,done,_=env.step(cmd.tolist());ended=bool(done or env.check_success())
                _,ct=event(observations,pos)
                table.append(dict(episode=expert['e'],task=task,arm=arm,source=source['e'],grasp=int(ct is not None),
                                  confirmed=ct,executed=len(pos)-1,horizon=len(source['cmd']),target_error_cm=100*np.linalg.norm(estimate-target)))
    finally:env.close()
    dump_rows(dest/'cases.csv',table)
    (dest/'verified.json').write_text(json.dumps(dict(train=len(bank),validation=len(val),cases=sha(dest/'cases.csv'),bank=sha(saved),
                    code=sha(__file__),protocol=sha(HERE/'protocol.md'))))
def report(out):
    rr=[];src=W/'initial_object_approach/CPU_7556508'
    old=read(src/'verified.json');assert sha(src/'cases.csv')==old['rows']
    for t in range(10):
        d=out/f'task_{t}';assert read(d/'verified.json')['cases']==sha(d/'cases.csv')
        rr+=rows(d/'cases.csv')
    assert len(rr)==len({(r['arm'],r['episode']) for r in rr})==210
    joined=rr+rows(src/'cases.csv')
    assert len({(r['arm'],r['episode']) for r in joined})==420
    totals={a:sum(int(r['grasp']) for r in joined if r['arm']==a) for a in sorted(set(x['arm'] for x in joined))}
    assert all(totals[k]==v for k,v in old['scores'].items())
    dump_rows(out/'cases.csv',joined)
    eligible=totals['dino']>max(totals['prior'],totals['dino_shuffled'])
    (out/'verified.json').write_text(json.dumps(dict(totals=totals,eligible=eligible,rows=sha(out/'cases.csv'),
                         new_physical_windows=len(rr),cases=70),indent=2))
    print(totals,eligible)
if __name__=='__main__':
    if sys.argv[1]=='report':report(Path(sys.argv[2]))
    else:run(int(sys.argv[1]),Path(sys.argv[2]))
