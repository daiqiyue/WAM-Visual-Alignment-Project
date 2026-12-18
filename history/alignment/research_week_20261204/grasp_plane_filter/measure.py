"""Estimate grasp target location with a clean-fitted planar observation model."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ALIGN = HERE.parents[1]
ROOT = ALIGN.parent
TRANSFER = ALIGN / 'v321_grasp_background_transfer'
VISION = ('memory', 'dino')
MODES = ('proprio_time', *VISION)

def read(path):
    return json.loads(Path(path).read_bytes())

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def save_csv(path, rows):
    with path.open('x', newline='') as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def project_to_plane(pixel, calibration, center):
    eye = np.asarray(calibration['world_xyz'])
    camray = np.r_[(63.5-np.asarray(pixel))*np.tan(np.deg2rad(calibration['fovy']/2))/64, -1.]
    ray = np.asarray(calibration['world_rotation']) @ camray
    if abs(ray[2]) < 1e-10 or (center[2]-eye[2])/ray[2] <= 0:
        return center.copy(), True
    return eye + ray*((center[2]-eye[2])/ray[2]), False

def design(rows, arm):
    x = np.array([r['proprio_time'] for r in rows])
    if arm != 'proprio_time':
        x = np.column_stack((x, [r[arm][0] for r in rows]))
    return x

def heldout_pixel(x, y, query):
    # Dual form of v182's ridge with equal episode weights and penalty 0.7.
    mu = x.mean(axis=0)
    sigma = np.maximum(x.std(axis=0), .04)
    z = (x-mu)/sigma
    beta = np.linalg.solve(z@z.T + .7*len(z)*np.eye(len(z)), y-y.mean(axis=0))
    return 128*np.clip(y.mean(axis=0) + ((query-mu)/sigma) @ z.T @ beta, 0, 1)

def raw_row(group, case, parent, task, center, pixel, target, calib, in_frame):
    vals = {mode:project_to_plane(pixel[mode],calib,center) for mode in MODES}
    return dict(group=group, case=str(case), parent=str(parent), task=task, target=np.asarray(target),
                center=center, estimates={k:v[0] for k,v in vals.items()}, invalid=sum(v[1] for v in vals.values()),
                external_in_frame=bool(in_frame))

def coefficient(delta, residual):
    denom = np.sum(delta*delta)
    return float(np.clip(np.sum(delta*residual)/denom, 0, 1)) if denom else 0.

def limit(vector, cap):
    return vector * min(1.,cap/max(np.linalg.norm(vector),1e-12))

def innovation(r, arm):
    return r['estimates'][arm]-r['estimates']['proprio_time']

def prior(r, gain):
    return r['center'] + gain*(r['estimates']['proprio_time']-r['center'])

def train_filter(crossfit):
    delta=np.array([r['estimates']['proprio_time']-r['center'] for r in crossfit])
    g=coefficient(delta,np.array([r['target']-r['center'] for r in crossfit]))
    caps={}; gains={}
    for arm in VISION:
        caps[arm]={t:float(np.quantile([np.linalg.norm(innovation(r,arm)) for r in crossfit if r['task']==t],.9)) for t in range(10)}
        delta=np.array([limit(innovation(r,arm),caps[arm][r['task']]) for r in crossfit])
        gains[arm]=coefficient(delta,np.array([r['target']-prior(r,g) for r in crossfit]))
    return g,caps,gains

def collect():
    plan=read(TRANSFER/'plan.json')
    fits=read(TRANSFER/'CPU_7231773/completed.json')
    labels={}
    for f,h in read(ALIGN/'v318_original_grasp_events/verified.json')['sources'].items():
        assert digest(f)==h
        for ep in read(f)['rows']:
            for label in ep['labels']:
                if label['lead']==16:
                    labels[ep['episode'],label['current'],label['target']]=label['world_point']
    calibration=read(ALIGN/'v142_projected_grasp/completed.json')
    assert calibration['used_original_clean_proprio_only'] and not calibration['used_Plus']
    manifest=read(ROOT/'dataset_split_v3.json')['episodes']
    by_id={e['episode_index']:e for e in manifest}
    cameras={e['task_index']:calibration['camera_calibration'][e['instruction']]['geometry']['external'] for e in manifest if e['split']=='train'}
    train=[]; valid=[]; centers={}
    saved=read(ALIGN/'v320_contact_lead_visual_probe/verified.json')['per_task']
    for f,h in plan['train_features'].items():
        assert digest(f)==h
        for task,allrows in read(f)['tasks'].items():
            t=int(task)
            def xyz(row):
                s=row['sample']
                assert by_id[s['episode']]['split']==s['split'] and by_id[s['episode']]['task_index']==t
                return labels[s['episode'],s['frame'],s['target']]
            tr=[r for r in allrows if r['sample']['split']=='train']
            va=[r for r in allrows if r['sample']['split']=='validation']
            centers[t]=np.median([xyz(r) for r in tr],axis=0)
            tx={a:design(tr,a) for a in MODES}
            uv=np.array([r['sample']['views'][0]['pixel_128'] for r in tr])/128.
            visible=np.array([r['sample']['views'][0]['in_frame'] for r in tr])
            for i,r in enumerate(tr):
                others=np.arange(len(tr))!=i
                use=visible & others
                pixel={a:heldout_pixel(tx[a][use],uv[use],tx[a][i]) for a in MODES}
                ref=np.median([xyz(k) for j,k in enumerate(tr) if j!=i],axis=0)
                ep=r['sample']['episode']
                train.append(raw_row('train',ep,ep,t,ref,pixel,xyz(r),cameras[t],visible[i]))
            for r in va:
                ep=r['sample']['episode']; view=r['sample']['views'][0]; pixel={}
                for a in MODES:
                    mean,scale,avg,weights=map(np.asarray,fits['fits'][task][0][a])
                    x=design([r],a)[0]
                    pred=128*np.clip(avg+((x-mean)/scale)@weights,0,1)
                    independent=heldout_pixel(tx[a][visible],uv[visible],x)
                    np.testing.assert_allclose(pred,independent,atol=1e-9,rtol=0)
                    if view['in_frame']:
                        px=np.linalg.norm(pred-view['pixel_128'])
                        assert abs(px-saved[task]['agentview']['held_px'][a][str(ep)])<1e-8
                    pixel[a]=pred
                valid.append(raw_row('validation',ep,ep,t,centers[t],pixel,xyz(r),cameras[t],view['in_frame']))
    assert len(train)==len(set(r['case'] for r in train))==308 and len(valid)==70
    assert {r['case'] for r in train}.isdisjoint(r['case'] for r in valid)
    return train,valid,centers,cameras,plan,fits

def evaluate(rows, model):
    g,caps,gains=model
    out=[]
    for r in rows:
        other=[k for k in rows if (k['group'],k['task'])==(r['group'],r['task'])]
        if r['group']=='plus':
            variation=r['case'].split('_')[-2]
            other=[k for k in other if k['case'].split('_')[-2]==variation]
        other.sort(key=lambda k:k['case'])
        idx=next(i for i,k in enumerate(other) if k['case']==r['case'])
        decoy=other[(idx+1)%len(other)]
        assert decoy['parent']!=r['parent']
        p=prior(r,g)
        predictions=dict(task_center=r['center'],pose_raw=r['estimates']['proprio_time'],pose_filtered=p)
        for a in VISION:
            predictions[a+'_raw']=r['estimates'][a]
            predictions[a+'_filtered']=p+gains[a]*limit(innovation(r,a),caps[a][r['task']])
        predictions['dino_shuffled']=p+gains['dino']*limit(innovation(decoy,'dino'),caps['dino'][r['task']])
        for m,v in predictions.items():
            err=100*(v-r['target'])
            out.append(dict(group=r['group'],case=r['case'],paired_clean=r['parent'],task=r['task'],model=m,
                            cm=np.linalg.norm(err),xy_cm=np.linalg.norm(err[:2]),z_cm=err[2],in_frame=r['external_in_frame'],
                            fallback_image_rays=r['invalid'],pred_xyz=json.dumps(v.tolist())))
    return out

def main():
    lock=read(HERE/'lock.json')
    assert all(digest(p)==h for p,h in lock['sha256'].items())
    tr,va,center,cam,plan,fits=collect()
    model=train_filter(tr)
    output=HERE/'results'
    output.mkdir()
    params=dict(pose_gain=model[0],caps=model[1],gains=model[2],centers={t:c.tolist() for t,c in center.items()})
    (output/'clean_fitted.json').write_text(json.dumps(params,indent=2))
    # Development rows enter only now, after all parameters have been written.
    for suite,job in [('clean','GPU_7231774'),('plus','GPU_7231775')]:
        data=read(TRANSFER/job/'completed.json')
        assert data['suite']==suite and data['fit_sha256']==digest(TRANSFER/'CPU_7231773/completed.json')
        for case,r in data['rows'].items():
            parent=r['clean']; t=int(plan['task_map'][str(int(parent[7:9]))]);v=r['views']['agentview']
            va.append(raw_row(suite,case,parent,t,center[t],v['predictions'],fits['state'][parent]['point'],cam[t],v['center']['in_frame']))
    assert len(va)==130
    rows=evaluate(va,model)
    save_csv(output/'cases.csv',rows)
    summary=[];taskrows=[]
    for suite in ('validation','clean','plus'):
        for name in dict.fromkeys(r['model'] for r in rows):
            part=[r for r in rows if r['model']==name and r['group']==suite]
            summary.append(dict(group=suite,model=name,n=len(part),mean_cm=np.mean([r['cm'] for r in part]),
                   mean_xy_cm=np.mean([r['xy_cm'] for r in part]),median_cm=np.median([r['cm'] for r in part]),
                   within_2cm=sum(r['cm']<=2 for r in part),external_in_frame=sum(r['in_frame'] for r in part)))
            for t in range(10):
                own=[r['cm'] for r in part if r['task']==t]
                taskrows.append(dict(group=suite,model=name,task=t,n=len(own),mean_cm=np.mean(own)))
    save_csv(output/'summary.csv',summary);save_csv(output/'tasks.csv',taskrows)
    err={(r['group'],r['model']):r['mean_cm'] for r in summary}
    gate=all(err[s,'dino_filtered']<min(err[s,m] for m in ('memory_filtered','pose_filtered','dino_shuffled')) for s in ('validation','plus'))
    (output/'verified.json').write_text(json.dumps(dict(lock=digest(HERE/'lock.json'),params=digest(output/'clean_fitted.json'),
        cases=digest(output/'cases.csv'),training_episodes=len(tr),valid_episodes=70,clean=20,plus=40,
        failed_ray_intersections=sum(r['invalid'] for r in va),passes=bool(gate),new_policy_updates=0,new_rollouts=0),indent=2))
    print(params['gains'],model[0],gate)
    print([(r['group'],r['model'],round(r['mean_cm'],2)) for r in summary])

if __name__=='__main__':
    main()
