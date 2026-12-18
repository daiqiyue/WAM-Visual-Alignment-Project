import json,os,sys
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.transform import Rotation
from research_week_20261204.object_relative_grasp.learn import W,read,sha,dump_rows,rows,labels,RangeFile,Trace,prepare_simulator_logging

HERE=Path(__file__).resolve().parent
ARMS=('expert','short','source_shift','receiver_prior','receiver_truth')

def after_contact(cmd,contact):
    open_cmd=cmd[:,6]<0
    candidates=np.flatnonzero(np.convolve(open_cmd.astype(int),np.ones(4,dtype=int),mode='valid')==4)
    later=candidates[candidates>contact]
    release=int(later[0]) if later.size else len(cmd)-1
    return release,min(len(cmd),max(contact+32,release+24))

def run(task,out):
    dest=out/f'task_{task}';dest.mkdir()
    spec=labels.checked()['tasks'][str(task)]
    rec={r['episode']:r for r in spec['records']}
    timings=read(W/'contact_pose_reference'/f'CPU_7550588_t{task}'/'labels.json')
    predictions=read(W/'initial_visual_grasp/GPU_7556609/validation_predictions.json')
    old={int(r['episode']):int(r['source']) for r in rows(W/'initial_visual_grasp/CPU_7556638/cases.csv') if r['arm']=='dino' and int(r['task'])==task}
    goal,={r['target'] for r in read(W.parent/'v320_contact_lead_visual_probe/plan.json')['tasks'][str(task)]['samples'] if r['split']=='train'}
    sys.path.insert(0,str(labels.probe.mine.VENDOR));os.environ['LIBERO_CONFIG_PATH']=str(labels.ROOT/'phase1/configs/libero')
    prepare_simulator_logging(dest)
    from libero.libero.envs.env_wrapper import ControlEnv
    from robosuite.utils.transform_utils import quat2axisangle
    def pose(obs):
        return np.r_[obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat'].copy()),obs['robot0_gripper_qpos']]
    env=ControlEnv(spec['bddl'],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
    env.seed(7);env.reset();train=[];validation=[];table=[]
    try:
        bank=W/'initial_object_approach/CPU_7556508'/f'task_{task}'/'library.npz'
        assert sha(bank)==read(bank.parent/'verified.json')['bank']
        with RangeFile(spec['url'],byte_limit=384*1024**2) as stream,h5py.File(stream,'r') as db,np.load(bank) as archive:
            for t in timings:
                e=t['episode'];ref=rec[e];assert ref['split']==t['split']
                g=db['data'][ref['raw_demo']]
                raw=g['actions'][:];cmd=raw[1:];poses=np.c_[g['obs/ee_states'][:],g['obs/gripper_states'][:]][:len(cmd)]
                with np.load(labels.ROOT/ref['source_input']) as proof:
                    assert sha(labels.ROOT/ref['source_input'])==ref['source_input_sha256']
                    np.testing.assert_array_equal(raw[proof['raw_frames']],proof['expert_actions'])
                xml=g.attrs['model_file'];xml=xml.decode() if isinstance(xml,bytes) else xml
                xml=labels.probe.relocated(xml,(labels.probe.mine.VENDOR/'libero/libero').resolve())
                s0,s1=g['states'][:2];env.reset_from_xml_string(xml);obs=env.set_init_state(s1)
                assert labels.qualified(pose(obs),poses[0],spec['limits'])
                trace=Trace(env)
                pred,=[p for p in trace.goals if p[0].lower() in ('in','on') and p[1]==goal]
                source=env.env.object_states_dict[goal].get_geom_state()['pos'].copy()
                receiver=env.env.object_states_dict[pred[2]].get_geom_state()['pos'].copy()
                contact=t['contact'];release,stop=after_contact(cmd,contact)
                entry=dict(episode=e,cmd=cmd[:stop],poses=poses[:stop],point=source,receiver=receiver,contact=contact,release=release,predicate=pred)
                if ref['split']=='train':
                    np.testing.assert_array_equal(archive[f'e{e}_point'],source)
                    np.testing.assert_array_equal(archive[f'e{e}_cmd'],entry['cmd'][:contact+32])
                    train.append(entry)
                else:
                    assert ref['split']=='validation'
                    validation.append((entry,xml,s0,s1,raw[0]))
        assert set(x['episode'] for x in train).isdisjoint(old) and {x['episode'] for x,*_ in validation}==set(old)
        prior=np.mean([x['receiver'] for x in train],axis=0)
        for expert,xml,s0,s1,warm in validation:
            e=expert['episode'];estimate=np.asarray(predictions[str(e)]['dino'])
            for arm in ARMS:
                env.reset_from_xml_string(xml);env.set_init_state(s0);env.step(warm.tolist());obs=env.set_init_state(s1)
                env.robots[0].controller.update(force=True);start=pose(obs)
                def distance(b):
                    rel=(start[:3]-estimate)-(b['poses'][0,:3]-b['point'])
                    rot=(Rotation.from_rotvec(start[3:6])*Rotation.from_rotvec(b['poses'][0,3:6]).inv()).magnitude()
                    return rel@rel+(.1*rot)**2
                b=expert if arm=='expert' else min(train,key=distance)
                if arm!='expert':assert b['episode']==old[e]
                length=b['contact']+32 if arm=='short' else len(b['cmd'])
                target_shift=estimate-b['point']
                recv_shift=(expert['receiver'] if arm=='receiver_truth' else prior)-b['receiver']
                pred=expert['predicate'];marks=[bool(env.env._eval_predicate(pred))];success=False
                for k in range(length):
                    command=b['cmd'][k].copy()
                    if arm!='expert':
                        if k%8==0:
                            now=pose(obs);ref=b['poses'][k]
                            frac=min(1,k/b['contact'])
                            shift=(1-frac)*(start[:3]-b['poses'][0,:3])+frac*target_shift
                            if k>b['contact'] and arm in ('receiver_prior','receiver_truth'):
                                progress=min(1,(k-b['contact'])/max(1,b['release']-b['contact']))
                                shift=(1-progress)*target_shift+progress*recv_shift
                            rot=(Rotation.from_rotvec(ref[3:6])*Rotation.from_rotvec(now[3:6]).inv()).as_rotvec()
                            correction=np.clip(.25*np.r_[(ref[:3]+shift-now[:3])/.05,rot/.5],-.4,.4)
                        command[:6]=np.clip(command[:6]+correction,-1,1)
                    obs,_,done,_=env.step(command.tolist())
                    marks.append(bool(env.env._eval_predicate(pred)));success=bool(env.check_success())
                    if done or success:break
                table.append(dict(episode=e,task=task,arm=arm,source=b['episode'],target=goal,predicate=' '.join(pred),
                    initial=int(marks[0]),ever=int(any(marks)),endpoint=int(marks[-1]),whole_task=int(success),executed=len(marks)-1,
                    release=b['release'],contact=b['contact'],receiver_prior_error_cm=100*np.linalg.norm(expert['receiver']-prior)))
    finally:env.close()
    dump_rows(dest/'cases.csv',table)
    (dest/'verified.json').write_text(json.dumps(dict(ntrain=len(train),nval=len(validation),train_episodes=[r['episode'] for r in train],
            code=sha(__file__),cases=sha(dest/'cases.csv'),protocol=sha(HERE/'protocol.md'))))
if __name__=='__main__':run(int(sys.argv[1]),Path(sys.argv[2]))
