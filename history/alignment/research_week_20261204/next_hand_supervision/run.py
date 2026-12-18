"""Cross-fit a next-hand displacement target and score its contribution to actions."""
import csv
import json
import hashlib
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from research_week_20261204.grasp_plane_filter.measure import read,save_csv

HERE=Path(__file__).resolve().parent
ALIGN=HERE.parents[1]
ROOT=ALIGN.parent
ARMS=('state','memory','dino','shuffled_dino')
def digest(f): return hashlib.sha256(Path(f).read_bytes()).hexdigest()

def ridge(x,y,u):
    mu=x.mean(0);s=np.maximum(x.std(0),.04);z=(x-mu)/s
    b=np.linalg.solve(z@z.T + len(x)*.7*np.eye(len(x)),y-y.mean(0))
    return y.mean(0)+(u-mu)/s@z.T@b

def hand(cam,calib):
    assert cam['name']=='robot0_eye_in_hand'
    rot=np.asarray(cam['rotation'])@np.asarray(calib['hand_to_camera_rotation']).T
    return cam['position']-rot@calib['grip_to_camera_in_hand']

def main():
    lock=read(HERE/'lock.json')
    assert all(digest(k)==h for k,h in lock['sources'].items())
    loc=read(ALIGN/'v318_original_grasp_events/plan.json')
    labels={}
    audit=read(ALIGN/'v318_original_grasp_events/verified.json')
    for f,h in audit['sources'].items():
        assert digest(f)==h
        for ep in read(f)['rows']:
            for item in ep['labels']:
                k=(ep['episode'],item['target'],item['contact_step'],item['lead'])
                assert k not in labels
                labels[k]=item
    names={e['task_index']:e['instruction'] for e in read(ROOT/'dataset_split_v3.json')['episodes'] if e['split']=='train'}
    cal=read(ALIGN/'v142_projected_grasp/completed.json')['camera_calibration']
    rows=[];rejected=[];matched=[];valid_ids=set();training_ids=set()
    for f,h in read(ALIGN/'v320_contact_lead_visual_probe/verified.json')['sources'].items():
        assert digest(f)==h
        for task,samples in read(f)['tasks'].items():
            records={r['episode']:r for r in loc['tasks'][task]['records']}
            c=cal[names[int(task)]]['geometry']['wrist']
            data=[]
            sampdir,=(ALIGN/'v320_contact_lead_visual_probe').glob('CPU_*_t'+task+'/completed.json')
            sref=read(sampdir);assert digest(sref['archive'])==sref['archive_sha256']
            with np.load(sref['archive']) as a:poses=a['states']
            assert len(poses)==len(samples)
            for r,pose in zip(samples,poses):
                s=r['sample'];eid=s['episode'];fr=s['frame'];key=(eid,s['target'],fr+16)
                now=labels[key+(16,)]
                if key+(8,) not in labels:
                    rejected.append(dict(episode=eid,reason='missing same-contact lead 8'));continue
                end=labels[key+(8,)]
                assert now['current']==fr and end['current']==fr+8
                rec=records[eid];path=ROOT/rec['source_input'];assert digest(path)==rec['source_input_sha256']
                with np.load(path) as a:
                    idx=np.searchsorted(a['raw_frames'],np.arange(fr,fr+4))
                    if idx[-1]>=len(a['raw_frames']) or not np.array_equal(a['raw_frames'][idx],np.arange(fr,fr+4)):
                        rejected.append(dict(episode=eid,reason='missing raw expert commands'));continue
                    commands=a['expert_actions'][idx,:3].reshape(12)
                start=hand(now['cameras'][1],c)
                matched.append(np.linalg.norm(start-pose[:3])*100)
                delta=(hand(end['cameras'][1],c)-start)*100
                body=(np.array(now['world_point'])-pose[:3])*100
                data.append((r,body,delta,commands))
            val=np.array([r[0]['sample']['split']=='validation' for r in data])
            tr=np.flatnonzero(~val);va=np.flatnonzero(val)
            ids=np.array([r[0]['sample']['episode'] for r in data])
            assert len(np.unique(ids))==len(ids)
            valid_ids.update(ids[va]);training_ids.update(ids[tr]);assert not valid_ids.intersection(training_ids)
            state=np.array([r[0]['proprio_time'] for r in data])
            designs={m:np.c_[state,np.array([r[0][m] for r in data]).reshape(len(data),-1)] for m in ('memory','dino')}
            designs.update(state=state,shuffled_dino=designs['dino'])
            body=np.array([r[1] for r in data]);delta=np.array([r[2] for r in data]);cmd=np.array([r[3] for r in data])
            estimated={m:np.full_like(delta,np.nan) for m in ARMS}
            fold=[tr[np.argsort(ids[tr])][i::5] for i in range(5)]
            for train,test in [(np.setdiff1d(tr,z),z) for z in fold]+[(tr,va)]:
                assert not np.intersect1d(train,test).size
                for m in ARMS:
                    source=train
                    if m=='shuffled_dino':
                        order=np.argsort(ids[train]);source=train.copy()
                        source[order]=np.roll(train[order],1);assert np.all(source!=train)
                    estimated[m][test]=ridge(designs[m][train],delta[source],designs[m][test])
            z={'state_action':state,'oracle_body':np.c_[state,body],'oracle_hand':np.c_[state,delta]}
            z.update({m:np.c_[state,estimated[m]] for m in ARMS})
            for m,x in z.items():
                assert np.isfinite(x).all()
                pred=ridge(x[tr],cmd[tr],x[va])
                for n,i in enumerate(va):
                    rows.append(dict(task=int(task),episode=int(ids[i]),method=m,action_mae=np.mean(abs(pred[n]-cmd[i])),
                                      hand_cm=np.linalg.norm(estimated[m][i]-delta[i]) if m in ARMS else ''))
    assert len(matched)+len(rejected)==378 and max(matched)<.2
    out=HERE/'results';out.mkdir()
    save_csv(out/'cases.csv',rows)
    if rejected:save_csv(out/'missing.csv',rejected)
    stats=[]
    for m in dict.fromkeys(r['method'] for r in rows):
        rr=[r for r in rows if r['method']==m]
        stats.append(dict(method=m,episodes=len(rr),action_mae=np.mean([r['action_mae'] for r in rr]),
            hand_cm=np.mean([r['hand_cm'] for r in rr]) if m in ARMS else ''))
    save_csv(out/'summary.csv',stats)
    by={r['method']:r for r in stats}
    passed=all(by['dino'][k]<min(by[m][k] for m in ('state','memory','shuffled_dino')) for k in ('action_mae','hand_cm')) and by['dino']['action_mae']<by['state_action']['action_mae']
    (out/'completed.json').write_text(json.dumps(dict(train=len(training_ids),validation=len(valid_ids),missing=rejected,
       maximum_hand_calibration_cm=max(matched),median_hand_calibration_cm=np.median(matched),candidate_passed=bool(passed),
       source_lock=digest(HERE/'lock.json'),results_sha256=digest(out/'cases.csv'),policy_updates=0,rollouts=0),indent=2))
    print(stats,passed)

if __name__=='__main__':main()
