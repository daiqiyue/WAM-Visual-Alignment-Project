import os,sys,json
from pathlib import Path
import numpy as np,h5py
from scipy.spatial.transform import Rotation
from research_week_20261204.scene_visual.validate import load,RangeFile,labels,prepare_simulator_logging,Trace
from research_week_20261204.grasp_handoff.model import load_policy,read,sha
from research_week_20261204.pre_release_geometry.control import load_events
HERE=Path(__file__).resolve().parent
def local(hand,obj):
    return Rotation.from_rotvec(hand[3:6]).inv().apply(obj-hand[:3])
def run(t,out):
    dest=out/f'task_{t}';dest.mkdir();prepare_simulator_logging(dest);s,train=load(t);donors={v['e']:v for v in train}
    spec=labels.checked()['tasks'][str(t)];source=load_events(t);schedules=load_policy()['tables']
    sys.path.insert(0,str(labels.probe.mine.VENDOR));os.environ['LIBERO_CONFIG_PATH']=str(labels.ROOT/'phase1/configs/libero')
    from libero.libero.envs.env_wrapper import ControlEnv
    from robosuite.utils.transform_utils import quat2axisangle
    env=ControlEnv(spec['bddl'],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False);env.seed(7);env.reset()
    table={};rejected={'no_check':0,'no_contact':0,'overlap':0,'pose':0}
    try:
        with RangeFile(spec['url'],byte_limit=384*1024**2) as stream,h5py.File(stream,'r') as db:
            for row in spec['records']:
                e=row['episode'];es=source.get(str(e),[])
                if not es:continue
                assert row['split']=='train' and e in donors
                g=db['data'][row['raw_demo']];xml=g.attrs['model_file'];xml=xml.decode() if isinstance(xml,bytes) else xml
                env.reset_from_xml_string(labels.probe.relocated(xml,(labels.probe.mine.VENDOR/'libero/libero').resolve()));tr=Trace(env)
                candidates=[]
                for ev in es:
                    ks=[int(k) for k,v in schedules[str(e)].items() if v['target']==ev['subject'] and int(k)<ev['release']-24]
                    if not ks:rejected['no_check']+=1;continue
                    k=max(ks);obs=env.set_init_state(g['states'][k+1])
                    hand=np.r_[obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat'].copy()),obs['robot0_gripper_qpos']]
                    if not labels.qualified(hand,donors[e]['pose'][k],spec['limits']):rejected['pose']+=1;continue
                    tr.record(env,None);ix=tr.names.index(ev['subject'])
                    if tr.samples[-1][1][ix]!=3:rejected['no_contact']+=1;continue
                    xyz=np.asarray(env.env.object_states_dict[ev['subject']].get_geom_state()['pos'])
                    candidates.append(dict(start=k,end=ev['release']-1,subject=ev['subject'],target=ev['target'],release_xy=ev['end'],
                        local=local(hand,xyz).tolist(),goal=ev['goal']))
                kept=[v for i,v in enumerate(candidates) if not any(i!=j and v['start']<q['end'] and q['start']<v['end'] for j,q in enumerate(candidates))]
                rejected['overlap']+=len(candidates)-len(kept)
                if kept:table[e]=kept
    finally:env.close()
    (dest/'records.json').write_text(json.dumps(dict(records=table,rejected=rejected,train_ids=s['train_ids'])))
if __name__=='__main__':run(int(sys.argv[1]),Path(sys.argv[2]))
