"""Find whether independently matched external-image features corroborate geometric projections."""

from collections import Counter
import json
import os
import subprocess

import cv2
import numpy as np

from v6.data import Windows
from v33.common import digest, now, sha, write

from .geometry import BASE, OUT


def sift_mutual(external_image, wrist_image):
    sift=cv2.SIFT_create(nfeatures=220,contrastThreshold=.025)
    a,b=[sift.detectAndCompute(cv2.cvtColor(image,cv2.COLOR_RGB2GRAY),None) for image in (external_image,wrist_image)]
    if a[1] is None or b[1] is None or min(len(a[0]),len(b[0]))<2:
        return np.zeros((0,4)),[len(a[0]),len(b[0])]
    matcher=cv2.BFMatcher(cv2.NORM_L2)

    def ratio(source, target):
        return {near.queryIdx:near.trainIdx for near,next_choice in matcher.knnMatch(source,target,k=2)
                if near.distance<.80*next_choice.distance}

    forward=ratio(a[1],b[1]); backward=ratio(b[1],a[1])
    pairs=[(*a[0][i].pt,*b[0][j].pt) for i,j in forward.items() if backward.get(j)==i]
    return np.array(pairs).reshape(-1,4),[len(a[0]),len(b[0])]


def evidence(records, split):
    data=Windows(split)
    actual=[]
    for row in records:
        table,frames=data.episode(row['episode'])
        anchor=row['anchor']
        assert anchor<len(table)
        sparse,n=sift_mutual(frames['image'][anchor],frames['wrist_image'][anchor])
        points=np.array([(*p['external_xy'],*p['wrist_xy']) for p in row['points']]).reshape(-1,4)
        yes=np.zeros(len(points),dtype=bool)
        nearest_pairs=[]
        if len(points) and len(sparse):
            distance=np.linalg.norm((points[:,None]-sparse[None]).reshape(len(points),len(sparse),2,2),axis=-1)
            agree=(distance<=6.).all(axis=-1)
            yes=agree.any(axis=-1)
            for source in np.flatnonzero(yes):
                choice=int(distance[source].max(axis=-1).argmin())
                nearest_pairs.append(dict(point_index=int(source),photo_match=sparse[choice].tolist(),
                                          distance_each_image=distance[source,choice].tolist(),
                                          near_projected_close=row['points'][int(source)]['near_projected_close']))
        actual.append(dict(episode=row['episode'],task=row['task'],anchor=anchor,keypoints_external_wrist=n,
                           geometric_projections=len(points),mutual_texture_matches=len(sparse),agreements=int(yes.sum()),
                           near_grasp_agreements=sum(p['near_projected_close'] for p in nearest_pairs),pairs=nearest_pairs))
    return actual


def run():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    raw=json.loads(OUT.read_text())
    job=raw['job']
    assert subprocess.check_output(['sacct','-X','-n','-P','-j',job,'-o','JobID,State,ExitCode'],text=True).strip()==f'{job}|COMPLETED|0:0'
    assert sha(BASE/'plan.json')==raw['source_plan_sha256'] and raw['Plus_images']==raw['new_train_updates']==0
    cv2.setNumThreads(1)
    rows={split:evidence(sorted(items,key=lambda v:digest(['v153_match_check',v['episode']]))[:60] if split=='train' else items,split)
          for split,items in raw['results'].items()}
    metrics={name:dict(episodes=len(r),geometric_projections=sum(x['geometric_projections'] for x in r),
                      independently_matched_points=sum(x['agreements'] for x in r),
                      independently_matched_near_grasp=sum(x['near_grasp_agreements'] for x in r),
                      supported_episodes_by_task=Counter(x['task'] for x in r if x['agreements'])) for name,r in rows.items()}
    output=BASE/'external_check.json'
    assert not output.exists()
    write(output,dict(utc=now(),job=os.environ['SLURM_JOB_ID'],original_geometry_gpu_or_cpu_job=job,geometry_sha256=sha(OUT),
                      metrics=metrics,rows=rows,new_train_updates=0,Plus_images=0,
                      limited_to='Independent SIFT texture matches that also land within 6 px of projections in both images. Texture-matching failure does not prove occlusion.'))
    print(metrics,flush=True)


if __name__=='__main__':
    run()
