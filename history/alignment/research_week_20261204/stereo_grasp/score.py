"""Evaluate frozen single-view readouts as a calibrated binocular target estimate."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from cameras import HERE, ALIGN, VIEWS, read

ARCHIVE = ALIGN/'v321_grasp_background_transfer'
ARMS = ('proprio_time','memory','dino')


def digest(p):
    return sha256(Path(p).read_bytes()).hexdigest()


def load_sources(ledger):
    for p, expected in ledger['sources'].items():
        assert digest(p)==expected
        yield read(p)


def locate(uv, cameras):
    rays = []
    for xy, camera in zip(uv, cameras):
        pos, rot, fovy = camera[:3], camera[3:12].reshape(3,3), camera[12]
        assert 0 < fovy < 180 and np.allclose(rot.T@rot, np.eye(3), atol=1e-8)
        # The two recorded RGB axes are flipped in LIBERO preprocessing.
        ray = rot @ np.r_[(63.5-xy)*np.tan(np.deg2rad(fovy)/2)/64, -1]
        rays.append(ray/np.linalg.norm(ray))
    a,b = rays
    coeff,_,rank,_=np.linalg.lstsq(np.stack([a,-b],axis=1), cameras[1,:3]-cameras[0,:3], rcond=None)
    points = cameras[:,:3] + np.asarray(rays)*coeff[:,None]
    return points.mean(axis=0), bool((coeff>0).all()), float(np.linalg.norm(np.cross(a,b))), int(rank)


def score(group, case, parent, task, point, cameras, views):
    if not all(view['center']['in_frame'] for view in views):
        return []
    cams = np.asarray(cameras,dtype=float)
    true_pixels = np.array([v['center']['pixel_128'] for v in views])
    for i,cam in enumerate(cams):
        local=(np.asarray(point)-cam[:3])@cam[3:12].reshape(3,3)
        depth=-local[2];assert abs(depth-views[i]['center']['depth'])<1e-9 and depth>0
        expected=63.5-64/np.tan(np.deg2rad(cam[12])/2)*local[:2]/depth
        np.testing.assert_allclose(expected,true_pixels[i],atol=1e-8,rtol=0)
    oracle,front,_,rank = locate(true_pixels,cams)
    oracle_cm = float(np.linalg.norm(oracle-point)*100)
    assert rank==2 and front and oracle_cm < 1e-6, (case, oracle_cm)
    rows=[]
    for arm in ARMS:
        pixels = np.array([v['predictions'][arm] for v in views])
        world,front,sine,rank = locate(pixels,cams)
        err = world-point
        rows.append(dict(group=group,case=case,paired_clean=parent,task=task,arm=arm,
                         distance_cm=float(np.linalg.norm(err)*100), xy_cm=float(np.linalg.norm(err[:2])*100),
                         dz_cm=float(err[2]*100),positive=int(front),rank=rank,parallax_sine=sine,
                         oracle_cm=oracle_cm,world_xyz_m=json.dumps(world.tolist())))
    return rows


def validation(fitted):
    clean = read(ALIGN/'v320_contact_lead_visual_probe/verified.json')
    assert clean['fit_clean_only']
    labels = {}
    for archive in load_sources(read(ALIGN/'v318_original_grasp_events/verified.json')):
        for episode in archive['rows']:
            if episode['split']!='validation':
                continue
            for label in episode['labels']:
                if label['lead']==16:
                    key=episode['episode'],label['target'],label['current']
                    assert key not in labels
                    labels[key]=label
    rows=[]; ids=set()
    for archive in load_sources(clean):
        for task, candidates in archive['tasks'].items():
            for r in candidates:
                sample=r['sample']
                if sample['split']!='validation':
                    continue
                episode=sample['episode'];assert episode not in ids and sample['lead']==16
                ids.add(episode)
                label=labels[episode,sample['target'],sample['frame']]
                cams=[];views=[]
                for i,(cam,center) in enumerate(zip(label['cameras'],sample['views'])):
                    assert cam['name']==center['name']==VIEWS[i]
                    cams.append(np.r_[cam['position'],np.ravel(cam['rotation']),cam['fovy']])
                    predictions={}
                    for arm in ARMS:
                        mean,scale,avg,w=map(np.asarray,fitted['fits'][task][i][arm])
                        x=np.asarray(r['proprio_time'])
                        if arm!='proprio_time':
                            x=np.r_[x,r[arm][i]]
                        predictions[arm]=np.clip(avg+((x-mean)/scale)@w,0,1)*128
                        if center['in_frame']:
                            err=np.linalg.norm(predictions[arm]-center['pixel_128'])
                            expected=clean['per_task'][task][VIEWS[i]]['held_px'][arm][str(episode)]
                            assert abs(err-expected)<1e-9
                    views.append(dict(center=center,predictions=predictions))
                rows.extend(score('validation',episode,episode,task,label['world_point'],cams,views))
    return rows,len(ids)


def development(fitted, folder):
    sources={}
    result=[];sizes={}
    original=read(ARCHIVE/'plan.json')
    rows_by_suite={}
    for suite,job in [('clean','GPU_7231774'),('plus','GPU_7231775')]:
        f=ARCHIVE/job/'completed.json'
        sources[str(f)]=digest(f)
        archive=read(f)
        assert archive['plan']==original['identity_sha256'] and archive['fit_sha256']==digest(ARCHIVE/'CPU_7231773/completed.json')
        data=archive['rows']
        rows_by_suite[suite]=data
        camera_file=folder/suite/(suite+'_cameras.json')
        cams=read(camera_file);sources[str(camera_file)]=digest(camera_file)
        assert data.keys()==cams.keys()
        sizes[suite]=len(data)
        for cid,r in data.items():
            parent=r['clean']
            state=fitted['state'][parent]
            assert r['stamp']['frame']==state['frame']
            assert sha256(np.asarray(cams[cid],dtype=np.float64).tobytes()).hexdigest()==r['stamp']['cameras']
            result.extend(score(suite,cid,parent,int(parent[7:9]),state['point'],cams[cid],[r['views'][k] for k in VIEWS]))
    for cid,parent in original['pairs'].items():
        a=rows_by_suite['plus'][cid]['stamp'];b=rows_by_suite['clean'][parent]['stamp']
        assert all(a[k]==b[k] for k in ['exact_physics_hash','archive_state_hash','frame','proprio'])
        wrist_plus=rows_by_suite['plus'][cid]['views'][VIEWS[1]]
        wrist_clean=rows_by_suite['clean'][parent]['views'][VIEWS[1]]
        assert all(wrist_plus[k]==wrist_clean[k] for k in ('center','camera','mask_pixels'))
        for case,stamp in ((cid,a),(parent,b)):
            assert stamp==read(original['old_frame_reports'][case])['frames']['16']
    return result,sizes,sources


def main(folder):
    fitted=read(ARCHIVE/'CPU_7231773/completed.json')
    assert fitted['clean_validation_exact']
    points,n=validation(fitted)
    if folder is None:
        print('clean validation',n,len(points)//3)
        for arm in ARMS:
            print(arm,np.mean([r['distance_cm'] for r in points if r['arm']==arm]))
        return
    dev,sizes,sources=development(fitted,folder)
    sizes['validation']=n
    rows=points+dev
    with (folder/'locations.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    metrics={}
    lines=['# 稳定抓取前 16 步的三维物体定位','',
           '固定同一批 clean 拟合的二维读出，在外部和腕部相机分别预测物体中心，再由各自标定恢复世界坐标。评价距离是世界坐标三维欧氏距离。','',
           '| 数据 | 输入 | 可评分 / 已有 | 平均误差 cm | 中位数 cm | 2 cm 内 | 双正深度 |','|---|---|---:|---:|---:|---:|---:|']
    for group in ('validation','clean','plus'):
        metrics[group]={}
        for arm in ARMS:
            selected=[r for r in rows if r['group']==group and r['arm']==arm]
            vals=np.asarray([r['distance_cm'] for r in selected])
            m=dict(n=len(selected),available=sizes[group],mean=float(vals.mean()),median=float(np.median(vals)),
                   within2=int((vals<=2).sum()),positive=sum(r['positive'] for r in selected),rank_deficient=sum(r['rank']<2 for r in selected))
            metrics[group][arm]=m
            lines.append(f"| {group} | {arm} | {m['n']}/{m['available']} | {m['mean']:.2f} | {m['median']:.2f} | {m['within2']} | {m['positive']} |")
    paired=[]
    for cid in sorted({r['case'] for r in dev if r['group']=='plus'}):
        for arm in ARMS:
            r=next(row for row in dev if row['group']=='plus' and row['case']==cid and row['arm']==arm)
            ref=[row for row in dev if row['group']=='clean' and row['case']==r['paired_clean'] and row['arm']==arm]
            if ref:
                paired.append(dict(case=cid,paired_clean=r['paired_clean'],arm=arm,change_cm=r['distance_cm']-ref[0]['distance_cm']))
    with (folder/'paired_changes.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(paired[0]));w.writeheader();w.writerows(paired)
    gate=all(metrics[g]['dino']['mean'] < min(metrics[g][a]['mean'] for a in ('proprio_time','memory')) for g in ('validation','plus'))
    lines+=['', '满足下一步定位目标筛查条件。' if gate else '未通过预定的定位筛查条件，当前不为这一读出新增策略训练。','',
            '70 条有标签的独立 clean 验证示范来自 71 条保留验证示范。开发组的 40 个背景快照共享 20 个物理起点；均沿用 clean 策略到达的抓取前状态。独立相机投影存在画面边界，只对两视角投影均在画内的样本评分。标定只用于诊断，物体中心与夹爪的理想接触点可以不同。','',
            '[逐样本误差](locations.csv) · [同物理快照的误差变化](paired_changes.csv)']
    (folder/'findings.md').write_text('\n'.join(lines)+'\n')
    for p in [HERE/'plan.md',HERE/'score.py',HERE/'cameras.py',ARCHIVE/'CPU_7231773/completed.json',ALIGN/'v318_original_grasp_events/verified.json',ALIGN/'v320_contact_lead_visual_probe/verified.json']:
        sources[str(p)]=digest(p)
    (folder/'verified.json').write_text(json.dumps(dict(metrics=metrics,passes=gate,source_hashes=sources,
        paired_count=len(paired)//3,max_oracle_cm=max(r['oracle_cm'] for r in rows),new_rollouts=0), indent=2))
    print((folder/'findings.md').read_text())


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else None)
