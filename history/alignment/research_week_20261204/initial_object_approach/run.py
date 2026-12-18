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
    prior=W/'object_relative_grasp/warm_7556340/verified.json';assert read(prior)['scores']['expert']==70 and not read(prior)['eligible']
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
    try:
        with RangeFile(spec['url'],byte_limit=384*1024**2) as stream,h5py.File(stream,'r') as db:
            for r in times:
                e=r['episode'];source=rec[e];assert r['split']==source['split']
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
                if r['split']=='train':
                    bank.append(entry)
                else:
                    assert r['split']=='validation'
                    val.append((entry,xml,s0,s1,cmd[0]))
        assert set(b['e'] for b in bank).isdisjoint(s['e'] for s,*_ in val)
        arrays={}
        for b in bank:
            for k in ('pose','cmd','point','contact'):arrays[f"e{b['e']}_{k}"]=b[k]
        np.savez_compressed(dest/'library.npz',**arrays)
        prior_point=np.mean([b['point'] for b in bank],axis=0)
        for expert,xml,s0,s1,first in val:
            for arm in ('expert','prior','true_position'):
                env.reset_from_xml_string(xml);env.set_init_state(s0);env.step(first.tolist())
                obs=env.set_init_state(s1);env.robots[0].controller.update(force=True)
                start=proprio(obs);trace=Trace(env);ix=trace.names.index(goal);target=env.sim.data.body_xpos[trace.bodies[ix]].copy()
                np.testing.assert_array_equal(target,expert['point'])
                estimate=prior_point if arm=='prior' else target
                def distance(b):
                    relative=(start[:3]-estimate)-(b['pose'][0,:3]-b['point'])
                    rot=(Rotation.from_rotvec(start[3:6])*Rotation.from_rotvec(b['pose'][0,3:6]).inv()).magnitude()
                    return relative@relative+(.10*rot)**2
                source=expert if arm=='expert' else min(bank,key=distance)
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
    (dest/'verified.json').write_text(json.dumps(dict(train=len(bank),validation=len(val),cases=sha(dest/'cases.csv'),bank=sha(dest/'library.npz'),
                    code=sha(__file__),protocol=sha(HERE/'protocol.md'))))
def report(out):
    r=[];files={};train=0
    for task in range(10):
        d=out/f'task_{task}';p=read(d/'verified.json')
        assert p['cases']==sha(d/'cases.csv') and p['bank']==sha(d/'library.npz')
        r+=rows(d/'cases.csv');files[str((d/'library.npz').absolute())]=p['bank'];train+=p['train']
    assert len(r)==len({(x['arm'],x['episode']) for x in r})==210
    score={m:sum(int(x['grasp']) for x in r if x['arm']==m) for m in ('expert','prior','true_position')}
    dump_rows(out/'cases.csv',r)
    (out/'verified.json').write_text(json.dumps(dict(scores=score,eligible=score['expert']>=63 and score['true_position']>=49 and score['true_position']-score['prior']>=4,
         assets=files,train=train,valid=70,rows=sha(out/'cases.csv')),indent=2))
    print(score)
if __name__=='__main__':
    if sys.argv[1]=='report':report(Path(sys.argv[2]))
    else:run(int(sys.argv[1]),Path(sys.argv[2]))
