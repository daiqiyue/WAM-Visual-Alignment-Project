"""Validate both real training traces, restores, and paired validation outcomes."""

import json
from pathlib import Path
import sys

import numpy as np

from v33.common import now, sha, write
from v166_clean_object_motion_readout.probe import read, slurm_done
from v203_foreground_attention_audit.audit import boot_average

from .trial import ARMS, BASE, SHORT, checked


def run(job):
    slurm_done(job)
    p=checked()
    root=BASE/f'GPU_{job}'
    result_path=root/'completed.json'
    result=read(result_path)
    assert result['job']==job and result['plan']==p['identity_sha256']
    assert result['original_clean_only'] and result['no_teacher_in_policy'] and result['new_rollouts']==result['shared_writes']==0
    before=root/'initial.json'
    initial=read(before)
    assert sha(before)==result['initial_sha256'] and result['equal_shared_weight']==initial['weight']>0
    cached=read(p['verification_initial'])
    for row, actual in zip(cached['rows'], initial['validation']['attention'],strict=True):
        assert row['episode']==actual['window']['episode_index'] and row['frame']==actual['window']['frame']
        scores=actual['gaps']
        for arm,name in [('four_sites','coarse_moving_above_still'),('silhouette','dense_moving_above_still')]:
            assert np.isclose(float(scores[arm]>0) if scores[arm] else .5,row[name][0])
    traces={}
    for arm in ARMS:
        arm_result=result['arms'][arm]
        trace=root/f'{arm}_updates.jsonl'
        assert arm_result['updates']==SHORT and sha(trace)==arm_result['trace_sha256']
        assert arm_result['coverage']['split']=='train' and all(arm_result['restore'].values())
        assert arm_result['gradient']['video_lora_gradient']>0 and arm_result['gradient']['direct_current_wrist']
        assert arm_result['fingerprint']!=initial['fingerprint']
        d=[json.loads(line) for line in trace.read_text().splitlines()]
        assert len(d)==len(p['schedule'])==SHORT
        for line,spec in zip(d,p['schedule'],strict=True):
            assert line['step']==spec['index']+1 and line['key']==spec['reference']['key']
            assert (line['auxiliary'] is None)==(spec['label'] is None)
            assert np.isfinite(line['action']) and (line['auxiliary'] is None or np.isfinite(line['auxiliary']))
        traces[arm]=dict(trace=str(trace),auxiliary_updates=sum(x['auxiliary'] is not None for x in d),coverage=arm_result['coverage'])
    assert result['arms'][ARMS[0]]['fingerprint']!=result['arms'][ARMS[1]]['fingerprint']
    four,dense=(result['arms'][arm]['validation'] for arm in ARMS)
    assert [row['key'] for row in four['action']]==[row['key'] for row in dense['action']]
    rows=[]
    for baseline,new in zip(four['attention'], dense['attention'],strict=True):
        assert baseline['window']==new['window']
        b,s=(r['gaps']['silhouette'] for r in (baseline,new))
        rows.append(dict(episode=baseline['window']['episode_index'],window=baseline['window'],
                         dense_feature_nll_difference=new['dense_pair_error']-baseline['dense_pair_error'],
                         dense_feature_rank_difference=float(s>0)-float(b>0),
                         four_site_dense_rank=float(b>0),new_dense_rank=float(s>0)))
    stats=boot_average(rows,('dense_feature_nll_difference','dense_feature_rank_difference',
                          'four_site_dense_rank','new_dense_rank'),10_000,205)
    gate=(stats['dense_feature_nll_difference']['episode95'][1]<0
          and dense['action_mae']<=1.02*four['action_mae'] and dense['first_four']<=1.02*four['first_four'])
    report=dict(utc=now(),job=job,result_sha256=sha(result_path),plan=p['identity_sha256'],
                all_restores_and_no_future_input_verified=True,original_clean_only=True,
                short_updates_per_arm=SHORT,matched_same_weight=result['equal_shared_weight'],traces=traces,
                clean_action_mae={a:result['arms'][a]['validation']['action_mae'] for a in ARMS},
                clean_first_four_mae={a:result['arms'][a]['validation']['first_four'] for a in ARMS},
                paired_by_episode=stats,nominate_for_long_run=gate,rows=rows,new_rollouts=0)
    assert not (BASE/'verified.json').exists()
    write(BASE/'verified.json',report)
    print(stats,report['clean_action_mae'],gate,flush=True)


if __name__=='__main__':
    run(sys.argv[1])
