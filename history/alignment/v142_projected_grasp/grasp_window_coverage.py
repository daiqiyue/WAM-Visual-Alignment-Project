"""Measure clean temporal label coverage without touching a training run."""

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from v6.data import Windows
from v33.common import now, sha, write
from v94_parallel_predictive_evaluation.result_audit.audit import read
from v128_clean_motion_prior.retrieval import read_episode
from v142_projected_grasp.camera_geometry import BASE, point_and_rotation, project
from v141_clean_carry_targets.pose_probe import LABEL


COVERAGE=BASE/'grasp_window_coverage.json'
DELAYS=(4,8,12)
FIRST,LAST=5000,10000


def dense(split,events,cameras,sign):
    dataset=Windows(split); per_episode=defaultdict(list); records=[]
    for r in events:
        assert r['split']==split
        per_episode[r['episode']].append(r)
    for e in dataset.episodes:
        n=e['episode_index']; observed,actions=read_episode(dataset,e)
        wrist=cameras[e['instruction']]['geometry']['wrist']
        for entry in per_episode[n]:
            step=entry['close_step']
            assert actions[step,6]<.5 and step>=8
            for lead in range(DELAYS[0],DELAYS[-1]+1):
                anchor=step-lead
                if anchor<0 or not np.all(actions[anchor:step,6]>.5):continue
                xyz,rotation=point_and_rotation(observed[anchor],wrist,'wrist')
                valid,xy,depth=project(observed[step,:3],xyz,rotation,wrist['fovy'])
                record=dict(episode=n,task=e['task_index'],frame=anchor,close=step,delay=lead,split=split,
                       within_frustum=valid,depth=depth,label_xy=(np.asarray(xy)*sign).tolist() if valid else None)
                records.append(record)
    assert len({(row['episode'],row['frame']) for row in records})==len(records)
    return records


def summary(records):
    fine=[r for r in records if r['within_frustum']]
    return dict(windows=len(records),valid=len(fine),valid_episodes=len({r['episode'] for r in fine}),
                by_task=dict(sorted(Counter(r['task'] for r in fine).items())),
                by_delay=dict(sorted(Counter(r['delay'] for r in fine).items())))


def main():
    geo=BASE/'completed.json';axis=BASE/'dataset_pixel_axes.json'; original,geometry,pixels=(read(s) for s in (LABEL,geo,axis))
    assert not original['Plus_data_read'] and not geometry['used_Plus'] and pixels['only_original_clean_images']
    sign=np.asarray(pixels['signs']);assert sign.tolist()==[-1,-1]
    results={name:dense(name,original['per_event'][name],geometry['camera_calibration'],sign) for name in ('train','validation')}
    coarse={k:[r for r in v if r['delay'] in DELAYS] for k,v in results.items()}
    keyed={(r['episode'],r['frame']):r for r in results['train']}
    assert len([r for r in coarse['train'] if r['delay']==8 and r['within_frustum']])==538
    assert len([r for r in coarse['validation'] if r['delay']==8 and r['within_frustum']])==124
    training=Windows('train');eligible=[]
    for index in range(FIRST,LAST):
        sample=training.spec(index); match=keyed.get((sample['episode_index'],sample['frame']))
        if match is not None and match['within_frustum']:
            assert sample['task_index']==match['task']
            eligible.append(dict(index=index,**match))
    assert not {r['episode'] for r in results['train']}&{r['episode'] for r in results['validation']}
    record=dict(utc=now(),status='original_clean_temporal_target_coverage_complete',only_original_clean=True,policy_updates=0,rollouts=0,
           sources={str(p):sha(p) for p in (LABEL,geo,axis,Path(__file__))},range_normal_training=[FIRST,LAST],
           existing_sampler_total=LAST-FIRST,existing_sampler_visible=len(eligible),existing_sampler_unique_visible=len({(r['episode'],r['frame']) for r in eligible}),
           existing_sampler_coverage=summary(eligible),horizon_metrics={k:summary(v) for k,v in coarse.items()},
           self_occlusion_status='Not evaluated for added anchors. Frustum coverage alone does not establish visibility.',
           sparse_train_targets=coarse['train'],held_labels_unchanged_at8=[r for r in coarse['validation'] if r['delay']==8],
           existing_path_eligible=eligible)
    assert not COVERAGE.exists();write(COVERAGE,record)
    print('original sampler',record['existing_sampler_visible'],'of',LAST-FIRST,record['existing_sampler_coverage'],flush=True)
    print('4/8/12 frames',record['horizon_metrics'],flush=True)


if __name__=='__main__':
    main()
