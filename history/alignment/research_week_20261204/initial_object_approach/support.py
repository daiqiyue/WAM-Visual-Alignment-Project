"""Audit initial object-position overlap across clean episodes, in metres before display."""
import json,sys,os,hashlib
from pathlib import Path
import h5py
import numpy as np
from .run import HERE,W,read,sha,rows,dump_rows,labels,RangeFile,Trace,prepare_simulator_logging

def run(task,out):
    dest=out/f'task_{task}';dest.mkdir()
    spec=labels.checked()['tasks'][str(task)]
    fitdir=HERE/'CPU_7556508'/f'task_{task}';assert read(fitdir/'verified.json')['bank']==sha(fitdir/'library.npz')
    with np.load(fitdir/'library.npz') as b:
        bank={int(k.split('_')[0][1:]):b[k] for k in b.files if k.endswith('_point')}
    times=read(W/'contact_pose_reference'/f'CPU_7550588_t{task}'/'labels.json')
    ids={r['episode'] for r in times if r['split']=='validation'}
    goal,={r['target'] for r in read(W.parent/'v320_contact_lead_visual_probe/plan.json')['tasks'][str(task)]['samples'] if r['split']=='train'}
    sys.path.insert(0,str(labels.probe.mine.VENDOR));os.environ['LIBERO_CONFIG_PATH']=str(labels.ROOT/'phase1/configs/libero');prepare_simulator_logging(dest)
    from libero.libero.envs.env_wrapper import ControlEnv
    env=ControlEnv(spec['bddl'],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False);env.seed(7);env.reset()
    table=[];hashes={'train':set(),'validation':{}}
    try:
        with RangeFile(spec['url'],byte_limit=128*1024**2) as f,h5py.File(f,'r') as h:
            for r in spec['records']:
                with np.load(labels.ROOT/r['source_input']) as archive:
                    state=archive['clean_raw_initial_state']
                    digest=hashlib.sha256(np.asarray(state,dtype=np.float64).tobytes()).hexdigest()
                if r['split']=='train':
                    hashes['train'].add(digest);continue
                if r['episode'] not in ids:continue
                hashes['validation'][r['episode']]=digest
                g=h['data'][r['raw_demo']];xml=g.attrs['model_file'];xml=xml.decode() if isinstance(xml,bytes) else xml
                env.reset_from_xml_string(labels.probe.relocated(xml,(labels.probe.mine.VENDOR/'libero/libero').resolve()))
                env.set_init_state(g['states'][1]);tr=Trace(env)
                xyz=env.sim.data.body_xpos[tr.bodies[tr.names.index(goal)]].copy()
                ds={k:100*np.linalg.norm(v-xyz) for k,v in bank.items()}
                best=min(ds,key=ds.get)
                table.append(dict(task=task,episode=r['episode'],x=xyz[0],y=xyz[1],z=xyz[2],nearest_train=best,
                                  nearest_cm=ds[best],training_locations_within_half_cm=sum(v<=.5 for v in ds.values())))
    finally:env.close()
    for r in table:r['identical_raw_state']=int(hashes['validation'][r['episode']] in hashes['train'])
    dump_rows(dest/'cases.csv',table)
def report(out):
    r=[v for t in range(10) for v in rows(out/f'task_{t}/cases.csv')];assert len(r)==70
    dump_rows(out/'cases.csv',r);d=np.array([float(x['nearest_cm']) for x in r])
    m=dict(n=70,same_raw_state=sum(int(v['identical_raw_state']) for v in r),within_1mm=int((d<=.1).sum()),
        within_5mm=int((d<=.5).sum()),nearest_median_cm=float(np.median(d)),nearest_max_cm=float(d.max()))
    (out/'verified.json').write_text(json.dumps(dict(metrics=m,rows=sha(out/'cases.csv')),indent=2))
    print(m)
if __name__=='__main__':
    if sys.argv[1]=='report':report(Path(sys.argv[2]))
    else:run(int(sys.argv[1]),Path(sys.argv[2]))
