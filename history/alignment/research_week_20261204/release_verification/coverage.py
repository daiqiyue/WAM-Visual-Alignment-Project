import csv,json,os,sys
from pathlib import Path
import h5py
import numpy as np
from research_week_20261204.scene_visual.validate import load,RangeFile,read,sha,Trace,labels,prepare_simulator_logging
HERE=Path(__file__).resolve().parent

def run(t,out):
    dest=out/f'task_{t}';dest.mkdir();prepare_simulator_logging(dest)
    receipt,_=load(t)
    spec=labels.checked()['tasks'][str(t)]
    sys.path.insert(0,str(labels.probe.mine.VENDOR));os.environ['LIBERO_CONFIG_PATH']=str(labels.ROOT/'phase1/configs/libero')
    from libero.libero.envs.env_wrapper import ControlEnv
    env=ControlEnv(spec['bddl'],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
    env.seed(7);env.reset()
    selected=set(receipt['train_ids']+receipt['val_ids'])
    tested=[];events=[];releases=0;censored=0
    try:
        with RangeFile(spec['url'],byte_limit=384*1024**2) as stream,h5py.File(stream,'r') as db:
            for row in spec['records']:
                e=row['episode'];split=row['split']
                if e not in selected:continue
                assert (split=='train' and e in receipt['train_ids']) or (split=='validation' and e in receipt['val_ids'])
                tested.append([e,split])
                g=db['data'][row['raw_demo']];actions=g['actions'][:];cmd=actions[:,6];states=g['states']
                assert len(states)==len(cmd) and np.isin(cmd,[-1,1]).all()
                triggers=[k for k in np.flatnonzero((cmd[:-1]>0)&(cmd[1:]<0))+1 if k>=4 and k+4<=len(cmd) and np.all(cmd[k-4:k]>0) and np.all(cmd[k:k+4]<0)]
                if not triggers:continue
                xml=g.attrs['model_file'];xml=xml.decode() if isinstance(xml,bytes) else xml
                xml=labels.probe.relocated(xml,(labels.probe.mine.VENDOR/'libero/libero').resolve());env.reset_from_xml_string(xml)
                trace=Trace(env)
                for r in triggers:
                    releases+=1
                    if r+16>=len(states):censored+=1;continue
                    frames=[int(r+offset) for offset in (-3,-2,-1,8,12,16)];trace.samples.clear()
                    for f in frames:
                        env.set_init_state(states[f]);trace.record(env,None)
                    for gi,p in enumerate(trace.goals):
                        if p[0].lower() not in ('in','on'):continue
                        subject=trace.subject_bodies[p[1]];si=trace.names.index(subject)
                        if not trace.movable[si] or sum(q[1][si]==3 for q in trace.samples[:3])<2:continue
                        truth=[q[-1][gi] for q in trace.samples[3:]]
                        lab='placed' if all(truth) else 'unplaced' if not any(truth) else 'transition'
                        events.append(dict(task=t,episode=e,split=split,raw_demo=row['raw_demo'],release=int(r),goal=p,label=lab,raw_frames=frames,observed=truth))
    finally:env.close()
    assert sorted(e for e,s in tested)==sorted(receipt['train_ids']+receipt['val_ids'])
    (dest/'records.json').write_text(json.dumps(dict(episodes=tested,events=events,releases=releases,censored=censored)))
if __name__=='__main__':run(int(sys.argv[1]),Path(sys.argv[2]))
