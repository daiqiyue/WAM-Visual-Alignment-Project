"""Learn clean-only component-size thresholds for the frozen robust atlas."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from v367_clean_static_background import atlas
from v368_clean_robust_background import fit as robust


BASE = Path(__file__).resolve().parent
PLAN = BASE / 'plan.json'
THRESHOLDS = BASE / 'thresholds.json'
QUANTILE = .95
MINIMUM_AREA = 9


def support(mask):
    if not mask.any():
        return np.zeros(mask.shape,dtype=np.int32),np.zeros(1,dtype=np.int32)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8),connectivity=8)
    area = stats[:,cv2.CC_STAT_AREA].copy()
    area[0] = 0
    return labels,area


def gate(mask,minimum):
    labels,areas = support(mask)
    kept = areas[labels]>=minimum
    assert not np.any(kept&~mask)
    return kept


def fixture():
    mask=np.zeros((20,20),dtype=bool)
    mask[1,1]=True
    mask[5:8,5:8]=True
    assert support(mask)[1].max()==9 and gate(mask,9).sum()==9


def frozen_bank():
    with np.load(robust.BASE/'clean_external_atlas.npz',allow_pickle=False) as bank:
        return list(zip(bank['low'],bank['high'],bank['allowed'],strict=True))


def freeze():
    fixture()
    src=robust.BASE/'verified.json'
    proof=atlas.read(src)
    assert proof['source_train_episodes']==308 and proof['plus_inputs']==0
    parent=robust.BASE/'clean_external_atlas.npz'
    assert atlas.hash_file(parent)==proof['artifact_sha256']
    files=(Path(__file__),BASE/'CPU.sbatch',src,parent,atlas.SPLIT,Path(atlas.__file__))
    p=dict(utc=atlas.stamp(),sources={str(f):atlas.hash_file(f) for f in files},no_plus_input=True,
           quantile=QUANTILE,minimum_component_area=MINIMUM_AREA,
           rule='per task, 95th percentile (higher) of maximum component area per original clean train episode plus one',
           validation='fixed independent clean videos; unchanged 9 temporal samples per episode')
    atlas.write_new(PLAN,p)


def run():
    cv2.setNumThreads(1)
    fixture()
    p=atlas.read(PLAN)
    assert p['no_plus_input'] and p['quantile']==QUANTILE and p['minimum_component_area']==MINIMUM_AREA
    assert all(atlas.hash_file(f)==h for f,h in p['sources'].items())
    bank=frozen_bank()
    root, training=atlas.episode_split('train')
    peaks=defaultdict(list)
    for row in training:
        task=row['task_index']
        areas=[support(atlas.project(rgb,*bank[task])[1])[1].max() for _,rgb in atlas.pristine_frames(root,row)]
        peaks[task].append(dict(episode=row['episode_index'],max_component=int(max(areas))))
    limits={task:max(MINIMUM_AREA,int(np.quantile([r['max_component'] for r in values],QUANTILE,method='higher'))+1)
            for task,values in peaks.items()}
    root, validation=atlas.episode_split('validation')
    held=[]
    for row in validation:
        task=row['task_index']
        for frame,rgb in atlas.pristine_frames(root,row):
            _, mask=atlas.project(rgb,*bank[task])
            kept=gate(mask,limits[task])
            held.append(dict(episode=row['episode_index'],frame=frame,task=task,before=int(mask.sum()),after=int(kept.sum())))
    assert len(held)==639 and len(limits)==10
    proof=dict(utc=atlas.stamp(),plan_sha256=atlas.hash_file(PLAN),training_episodes=len(training),validation_episodes=len(validation),
               no_plus_inputs=True,optimizer_updates=0,threshold_pixels=limits,training_episode_peaks=peaks,validation_frames=held,
               prior_changed_frames=sum(r['before']>0 for r in held),gated_changed_frames=sum(r['after']>0 for r in held),
               prior_changed_pixels=sum(r['before'] for r in held),gated_changed_pixels=sum(r['after'] for r in held))
    atlas.write_new(THRESHOLDS,proof)
    print({k:v for k,v in proof.items() if k not in ('training_episode_peaks','validation_frames')},flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('freeze','run'))
    {'freeze':freeze,'run':run}[cli.parse_args().stage]()
