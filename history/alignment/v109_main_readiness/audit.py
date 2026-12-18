import csv
import json
import os
from pathlib import Path
import unittest
from collections import Counter
from v33.common import ROOT,write,sha,now
from v6.data import Windows
from v66_arps.temporal import TargetTimeline
from v107_action_key_main.test_accounting import AccountingContracts
from v107_action_key_main.helpers import restore_coverage
from v107_action_key_main.common import assert_training_allowed

BASE=Path(__file__).parent


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    assert not (ROOT/'alignment/v107_action_key_main/plan.json').exists()
    try:assert_training_allowed()
    except RuntimeError:pass
    else:raise AssertionError('Latest human training hold must remain active')
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(AccountingContracts)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    assert result.wasSuccessful()
    train,val=Windows('train'),Windows('validation')
    assert len(train.episodes)==308 and len(val.episodes)==71
    assert not {e['episode_index'] for e in train.episodes}&{e['episode_index'] for e in val.episodes}
    lengths={e['episode_index']:e['length'] for e in train.episodes}
    timeline=TargetTimeline();specs=[];windows=set();episodes=set();points=[];per_episode={}
    for index in range(20000):
        spec=train.spec(index);ep=spec['episode_index'];frame=spec['frame'];length=lengths[ep]
        stage=next(s for s in range(3) if int(length*s/3)<=frame<max(int(length*s/3)+1,int(length*(s+1)/3)))
        targets=timeline.targets(frame,length)
        near,far=[g['valid'] for g in targets['horizons']]
        assert near==all(frame+offset<length for offset in [2,4,6,8])
        row=dict(update=index+1,episode_index=ep,frame=frame,task_index=spec['task_index'],stage=stage,
            complete_near_teacher_and_video_FM=near,complete_far_teacher=far,valid_action_slots=min(8,length-frame))
        specs.append(row);windows.add((ep,frame));episodes.add(ep)
        if index+1 in [16,2500,5000,10000,15000,20000]:
            points.append(dict(updates=index+1,episodes=len(episodes),unique_windows=len(windows),
                role='Deterministic sampler forecast, zero executed updates'))
    assert Counter(r['task_index'] for r in specs)=={i:2000 for i in range(10)}
    assert len(episodes)==308
    for ep in sorted(episodes):
        rr=[r for r in specs if r['episode_index']==ep]
        per_episode[ep]=dict(episode=ep,task_index=rr[0]['task_index'],length=lengths[ep],planned_exposures=len(rr),
            unique_windows=len({r['frame'] for r in rr}),early=sum(r['stage']==0 for r in rr),
            middle=sum(r['stage']==1 for r in rr),late=sum(r['stage']==2 for r in rr))
    assert all(all(r[stage]>0 for stage in ['early','middle','late']) for r in per_episode.values())
    # Exercise coverage restoration against the actual dataset class, without
    # decoding frames or claiming any sample was trained.
    before_decode=train.episode.cache_info().misses
    for index in range(16):
        spec=train.spec(index);train.coverage.add(f"episode{spec['episode_index']}:frame{spec['frame']}");train.episodes_used.add(spec['episode_index'])
    coverage=train.coverage_report();spec=train.spec(16)
    train.coverage.add(f"episode{spec['episode_index']}:frame{spec['frame']}");train.episodes_used.add(spec['episode_index'])
    restore_coverage(train,coverage);assert train.coverage_report()==coverage
    assert train.episode.cache_info().misses==before_decode
    with (BASE/'forecast_windows.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(specs[0]));writer.writeheader();writer.writerows(specs)
    with (BASE/'forecast_episodes.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(next(iter(per_episode.values()))));writer.writeheader();writer.writerows(per_episode.values())
    sources=['alignment/v6/data.py','alignment/v3/data.py','alignment/v66_arps/temporal.py','dataset_split_v3.json']
    sources += [str(q.relative_to(ROOT)) for q in (ROOT/'alignment/v107_action_key_main').iterdir() if q.suffix in ['.py','.sbatch']]
    sources += [str(q.relative_to(ROOT)) for q in BASE.iterdir() if q.suffix in ['.py','.sbatch']]
    summary=dict(status='completed_CPU_forecast_and_accounting_regression_not_training_admission',
        utc=now(),CPU_job=os.environ['SLURM_JOB_ID'],tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),
        actual_dataset_class_coverage_restore_passed=True,no_images_decoded=True,actual_policy_updates=0,
        model_loaded=False,new_GPU_jobs=0,new_rollouts=0,new_checkpoints=0,new_shared_assets=0,
        training_hold_active=True,planned_updates=20000,forecast_points=points,
        planned_stage_counts=dict(Counter(r['stage'] for r in specs)),
        planned_near_valid=sum(r['complete_near_teacher_and_video_FM'] for r in specs),
        planned_far_valid=sum(r['complete_far_teacher'] for r in specs),
        planned_full_action_windows=sum(r['valid_action_slots']==8 for r in specs),
        minimum_episode_exposures=min(r['planned_exposures'] for r in per_episode.values()),
        maximum_episode_exposures=max(r['planned_exposures'] for r in per_episode.values()),
        independent_validation_episodes=71,source_sha256={f:sha(ROOT/f) for f in sources},
        limitation='Metadata-only deterministic forecast, not observed data coverage or GPU qualification. Accounting tests use synthetic counters; no new teacher timing measurement. Original16qualification timing split unavailable.')
    write(BASE/'completed.json',summary)
    print('MAIN_READINESS_CPU_COMPLETE',json.dumps(points),flush=True)


if __name__=='__main__':main()
