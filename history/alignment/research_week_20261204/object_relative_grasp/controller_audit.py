"""Check data-generation settings and distinguish a cold controller reset from physical replay drift."""
import os,sys,json
from pathlib import Path
import h5py
import numpy as np
from .learn import HERE,W,read,rows,sha,dump_rows,labels,RangeFile,Trace,touching,event,prepare_simulator_logging

def run(task,out):
    dest=out/f'task_{task}';dest.mkdir()
    spec=labels.checked()['tasks'][str(task)]
    allrows=read(W/'contact_pose_reference'/f'CPU_7550588_t{task}'/'labels.json')
    chosen=sorted((r for r in allrows if r['split']=='train'),key=lambda r:r['episode'])[:3]
    record={r['episode']:r for r in spec['records']}
    target,={s['target'] for s in read(W.parent/'v320_contact_lead_visual_probe/plan.json')['tasks'][str(task)]['samples'] if s['split']=='train'}
    sys.path.insert(0,str(labels.probe.mine.VENDOR));os.environ['LIBERO_CONFIG_PATH']=str(labels.ROOT/'phase1/configs/libero')
    prepare_simulator_logging(dest)
    from libero.libero.envs.env_wrapper import ControlEnv
    env=ControlEnv(spec['bddl'],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
    env.seed(7);env.reset();table=[]
    try:
        with RangeFile(spec['url'],byte_limit=128*1024**2) as f,h5py.File(f,'r') as raw:
            attrs={}
            for name in ('env_args','env_info','env','control_freq'):
                if name in raw['data'].attrs:
                    val=raw['data'].attrs[name];val=val.decode() if isinstance(val,bytes) else val
                    try:val=json.loads(val)
                    except (ValueError,TypeError):val=str(val)
                    attrs[name]=val
            (dest/'source_metadata.json').write_text(json.dumps(attrs,indent=2))
            for r in chosen:
                e=r['episode'];g=raw['data'][record[e]['raw_demo']];start=r['frame']
                xml=g.attrs['model_file'];xml=xml.decode() if isinstance(xml,bytes) else xml
                xml=labels.probe.relocated(xml,(labels.probe.mine.VENDOR/'libero/libero').resolve())
                states=g['states'][:start+50];commands=g['actions'][:start+49];poses=g['obs/ee_states'][start:start+49]
                for mode in ('cold','sync_only','warm_reseat','warm_full'):
                    env.reset_from_xml_string(xml)
                    if mode.startswith('warm'):
                        obs=env.set_init_state(states[0])
                        for a in commands[:start+1]:
                            obs,_,_,_=env.step(a.tolist())
                        if mode=='warm_reseat':obs=env.set_init_state(states[start+1])
                    else:obs=env.set_init_state(states[start+1])
                    robot=env.robots[0];c=robot.controller
                    if mode in ('sync_only','warm_reseat'):c.update(force=True)
                    trace=Trace(env);ix=trace.names.index(target);pts=[];codes=[];errors=[]
                    for k in range(49):
                        d=env.sim.data;pairs=[(d.contact[i].geom1,d.contact[i].geom2) for i in range(d.ncon)]
                        codes.append(touching(pairs,*trace.finger_geoms,[trace.targets[ix]])[0]);pts.append(d.body_xpos[trace.bodies[ix]].copy())
                        errors.append(100*np.linalg.norm(obs['robot0_eef_pos']-poses[k,:3]))
                        if k<48:obs,_,_,_=env.step(commands[start+1+k].tolist())
                    _,t=event(codes,pts)
                    table.append(dict(task=task,episode=e,mode=mode,acquisition=int(t is not None),control_hz=env.env.control_freq,
                                   **{f'error_cm_{k}':errors[k] for k in (0,1,8,16,32,48)}))
    finally:env.close()
    dump_rows(dest/'cases.csv',table)
def report(out):
    r=[v for t in range(10) for v in rows(out/f'task_{t}/cases.csv')];assert len(r)==120
    dump_rows(out/'cases.csv',r);metrics={}
    for mode in sorted(set(x['mode'] for x in r)):
        s=[x for x in r if x['mode']==mode]
        metrics[mode]=dict(n=len(s),acquired=sum(int(x['acquisition']) for x in s),
                   mean_error_cm={k:float(np.mean([float(x[f'error_cm_{k}']) for x in s])) for k in (0,1,8,16,32,48)})
    (out/'verified.json').write_text(json.dumps(dict(metrics=metrics,sources=sha(out/'cases.csv')),indent=2))
    print(metrics)
if __name__=='__main__':
    if sys.argv[1]=='report':report(Path(sys.argv[2]))
    else:run(int(sys.argv[1]),Path(sys.argv[2]))
