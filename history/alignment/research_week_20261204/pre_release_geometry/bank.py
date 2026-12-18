import json,os,sys
from pathlib import Path
import h5py
import numpy as np
from research_week_20261204.scene_visual.validate import load,RangeFile,read,sha,labels,prepare_simulator_logging
HERE=Path(__file__).resolve().parent
W=HERE.parent

def position(env,name):
    return np.asarray(env.env.object_states_dict[name].get_geom_state()['pos'])[:2].copy()

def run(t,out):
    dest=out/f'task_{t}';dest.mkdir();prepare_simulator_logging(dest)
    s,bank=load(t);by={b['e']:b for b in bank};spec=labels.checked()['tasks'][str(t)]
    src=W/'release_verification/recovery_7559921'/f'task_{t}'/'records.json'
    rows=read(src);events={}
    for v in rows['events']:
        if v['split']=='train' and v['label']=='placed':
            assert v['episode'] in by and v['episode'] not in s['val_ids']
            events.setdefault(v['episode'],{}).setdefault(v['release'],[]).append(v)
    sys.path.insert(0,str(labels.probe.mine.VENDOR));os.environ['LIBERO_CONFIG_PATH']=str(labels.ROOT/'phase1/configs/libero')
    from libero.libero.envs.env_wrapper import ControlEnv
    env=ControlEnv(spec['bddl'],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
    env.seed(7);env.reset();records={}
    try:
        with RangeFile(spec['url'],byte_limit=384*1024**2) as stream,h5py.File(stream,'r') as db:
            for row in spec['records']:
                e=row['episode']
                if e not in events:continue
                assert row['split']=='train';b=by[e];g=db['data'][row['raw_demo']]
                xml=g.attrs['model_file'];xml=xml.decode() if isinstance(xml,bytes) else xml
                xml=labels.probe.relocated(xml,(labels.probe.mine.VENDOR/'libero/libero').resolve());env.reset_from_xml_string(xml)
                out_events=[]
                for r,v in sorted(events[e].items()):
                    if len(v)!=1:continue
                    v=v[0];_,subject,target=v['goal'];assert v['raw_demo']==row['raw_demo'] and b['cmd'][r-2,6]>0 and b['cmd'][r-1,6]<0
                    rel={}
                    for k in range(max(0,r-25),r-1):
                        if k%8:continue
                        f=k+1;env.set_init_state(g['states'][f]);rel[str(k)]=(position(env,subject)-position(env,target)).tolist()
                    env.set_init_state(g['states'][r]);end=(position(env,subject)-position(env,target)).tolist()
                    out_events.append(dict(release=r,subject=subject,target=target,role=s['names'].index(target),rel=rel,end=end,goal=v['goal']))
                if out_events:records[e]=out_events
    finally:env.close()
    (dest/'records.json').write_text(json.dumps(dict(records=records,bank=s['bank'],source=sha(src),training_ids=s['train_ids'])))
if __name__=='__main__':run(int(sys.argv[1]),Path(sys.argv[2]))
