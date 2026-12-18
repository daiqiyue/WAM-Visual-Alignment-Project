from pathlib import Path
import csv
import hashlib
import json

import numpy as np
import pyarrow.parquet as pq


ROOT=Path(__file__).resolve().parents[3]
ALIGN=ROOT/'alignment'
HERE=Path(__file__).resolve().parent

def read(p):
    return json.loads(p.read_bytes())

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def save_csv(path, rows):
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def measure(out):
    tasks=read(ALIGN/'v318_original_grasp_events/plan.json')['tasks']
    plan=read(ALIGN/'v320_contact_lead_visual_probe/plan.json')['tasks']
    verified=read(ALIGN/'v318_original_grasp_events/verified.json')
    label={}
    for f,h in verified['sources'].items():
        assert sha(Path(f))==h
        for episode in read(Path(f))['rows']:
            for v in episode['labels']:
                if v['lead']==16:
                    key=(episode['episode'],v['current'],v['target'])
                    assert key not in label
                    label[key]=v
    rows=[];excluded=[];used=[];max_current=0.
    for task in sorted(plan,key=int):
        records={r['episode']:r for r in tasks[task]['records']}
        meta,=(ALIGN/'v320_contact_lead_visual_probe').glob('CPU_*_t'+task+'/completed.json')
        proof=read(meta);archive=Path(proof['archive'])
        assert sha(archive)==proof['archive_sha256']
        with np.load(archive) as a: poses=a['states']
        samples=[]
        for s,pose in zip(plan[task]['samples'],poses,strict=True):
            ep=s['episode'];r=records[ep]
            event=label[ep,s['frame'],s['target']]
            path=ROOT/r['source_input']; pq_path=ROOT/r['original_parquet']
            assert sha(path)==r['source_input_sha256'] and sha(pq_path)==r['parquet_sha256']
            with np.load(path) as src:
                frames=src['raw_frames'];commands=src['expert_actions']
            idx=np.searchsorted(frames,[s['frame'],event['contact_step']])
            if idx[-1]>=len(frames) or not np.array_equal(frames[idx],[s['frame'],event['contact_step']]):
                excluded.append(dict(task=task,episode=ep,split=s['split'],reason='current or contact raw frame missing'));continue
            tab=pq.read_table(pq_path,columns=['observation.state','action','episode_index'])
            assert all(x==ep for x in tab['episode_index'].to_pylist()) and len(tab)==len(frames)
            converted = commands.copy()
            converted[:,6] = (1 - commands[:,6]) / 2
            np.testing.assert_allclose(np.asarray(tab['action'].to_pylist()),converted,rtol=0,atol=1e-6)
            series=np.asarray(tab['observation.state'].to_pylist())
            now=series[idx[0],:3];hand=series[idx[1],:3];point=np.asarray(event['world_point'])
            # Unit and row alignment across the original HDF5 and clean LeRobot export.
            dx=np.linalg.norm(now-pose[:3])*100;assert dx<.01,(ep,dx)
            max_current=max(max_current,dx)
            samples.append((s,now,point,hand))
            used.append(dict(task=int(task),episode=ep,split=s['split'],frame=s['frame'],contact=event['contact_step'],
                             now=now.tolist(),object_now=point.tolist(),hand_at_contact=hand.tolist()))
        tr=[r for r in samples if r[0]['split']=='train']
        absolute=np.mean([h for _,_,_,h in tr],axis=0)
        object_offset=np.mean([h-p for _,_,p,h in tr],axis=0)
        hand_offset=np.mean([h-a for _,a,_,h in tr],axis=0)
        for s,now,point,hand in samples:
            if s['split']!='validation':continue
            preds={'task_mean':absolute,'current_hand_plus_offset':now+hand_offset,'object_center':point,
                   'object_plus_offset':point+object_offset}
            for m,pred in preds.items():
                d=100*(pred-hand)
                rows.append(dict(task=int(task),episode=s['episode'],model=m,cm=np.linalg.norm(d),
                                 xy_cm=np.linalg.norm(d[:2]),vertical_cm=abs(d[2])))
    assert len(used)+len(excluded)==378
    out.mkdir()
    save_csv(out/'cases.csv',rows)
    if excluded:save_csv(out/'excluded.csv',excluded)
    (out/'labels.json').write_text(json.dumps(used))
    summary={m:{k:float(np.mean([r[k] for r in rows if r['model']==m])) for k in ('cm','xy_cm','vertical_cm')}
             for m in preds}
    ret=dict(data=summary,train=sum(r['split']=='train' for r in used),validation=sum(r['split']=='validation' for r in used),
             no_exact_frame=len(excluded),max_current_hand_difference_cm=max_current,
             protocol=sha(HERE/'protocol.md'),labels=sha(out/'labels.json'),cases=sha(out/'cases.csv'))
    (out/'completed.json').write_text(json.dumps(ret,indent=2))
    print(ret)

if __name__=='__main__':measure(HERE/'result')
