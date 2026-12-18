"""Rebuild only clean training assets after the physical validation decision."""
import json,os,sys
from pathlib import Path
import h5py
import numpy as np
from research_week_20261204.object_relative_grasp.learn import W,read,sha,labels,RangeFile,Trace,prepare_simulator_logging
from .run import after_contact,HERE

def export(task,out):
    gate=read(HERE/'CPU_7557567/verified.json');assert gate['gates']['extended']
    dest=out/f'task_{task}';dest.mkdir();prepare_simulator_logging(dest)
    spec=labels.checked()['tasks'][str(task)];rec={r['episode']:r for r in spec['records']}
    data=read(W/'contact_pose_reference'/f'CPU_7550588_t{task}'/'labels.json')
    approved=read(HERE/'CPU_7557567'/f'task_{task}'/'verified.json')['train_episodes']
    assert set(approved)=={r['episode'] for r in data if r['split']=='train'}
    goal,={r['target'] for r in read(W.parent/'v320_contact_lead_visual_probe/plan.json')['tasks'][str(task)]['samples'] if r['split']=='train'}
    old=W/'initial_object_approach/CPU_7556508'/f'task_{task}'/'library.npz'
    assert sha(old)==read(old.parent/'verified.json')['bank']
    sys.path.insert(0,str(labels.probe.mine.VENDOR));os.environ['LIBERO_CONFIG_PATH']=str(labels.ROOT/'phase1/configs/libero')
    from libero.libero.envs.env_wrapper import ControlEnv
    env=ControlEnv(spec['bddl'],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
    env.seed(7);env.reset();arrays={};receivers=[]
    try:
        with RangeFile(spec['url'],byte_limit=384*1024**2) as stream,h5py.File(stream,'r') as db,np.load(old) as archive:
            for r in data:
                e=r['episode']
                if e not in approved:continue
                ref=rec[e];assert r['split']==ref['split']=='train'
                g=db['data'][ref['raw_demo']];cmd=g['actions'][1:];pose=np.c_[g['obs/ee_states'][:],g['obs/gripper_states'][:]][:len(cmd)]
                xml=g.attrs['model_file'];xml=xml.decode() if isinstance(xml,bytes) else xml
                xml=labels.probe.relocated(xml,(labels.probe.mine.VENDOR/'libero/libero').resolve())
                env.reset_from_xml_string(xml);env.set_init_state(g['states'][1]);tr=Trace(env)
                pred,=[p for p in tr.goals if p[0].lower() in ('in','on') and p[1]==goal]
                point=env.env.object_states_dict[goal].get_geom_state()['pos'].copy()
                receiver=env.env.object_states_dict[pred[2]].get_geom_state()['pos'].copy()
                contact=r['contact'];release,stop=after_contact(cmd,contact)
                for k,v in dict(point=point,contact=contact,pose=pose[:contact+32],cmd=cmd[:contact+32]).items():
                    np.testing.assert_array_equal(archive[f'e{e}_{k}'],v)
                for k,v in dict(point=point,contact=contact,pose=pose[:stop],cmd=cmd[:stop],receiver=receiver,release=release).items():
                    arrays[f'e{e}_{k}']=v
                receivers.append(receiver)
    finally:env.close()
    arrays['receiver_prior']=np.mean(receivers,axis=0)
    np.savez_compressed(dest/'library.npz',**arrays)
    (dest/'verified.json').write_text(json.dumps(dict(train=len(approved),bank=sha(dest/'library.npz'),source=sha(old),gate=sha(HERE/'CPU_7557567/verified.json'))))
if __name__=='__main__':export(int(sys.argv[1]),Path(sys.argv[2]))
