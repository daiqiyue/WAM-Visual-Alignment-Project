"""Compare fixed validation traces after real native and foreground policy updates."""

import json
import sys

import numpy as np

from v33.common import now,sha,write
from v166_clean_object_motion_readout.probe import read,slurm_done
from v203_foreground_attention_audit.audit import boot_average

from .trial import ARMS,BASE,SHORT,checked


def group(rows):
    totals={}
    for row in rows:
        episode=row['window']['episode_index']
        totals.setdefault(episode,np.zeros(3))
        totals[episode]+=np.asarray([row['area'],row['rank_mass'],row['penalty_mass']])
    return {episode:values[1:]/values[0] for episode,values in totals.items()}


def run(job):
    slurm_done(job)
    p=checked()
    folder=BASE/f'GPU_{job}'
    path=folder/'completed.json'
    run=read(path)
    assert run['plan']==p['identity_sha256'] and run['job']==job
    assert run['original_clean_only'] and run['original_inference_interface'] and run['shared_writes']==run['new_rollouts']==0
    initial_path=folder/'initial.json'
    assert sha(initial_path)==run['initial_sha256']
    initial=read(initial_path)
    frozen=read(p['fit_result'])
    baseline=group(initial['validation']['boundaries'])
    assert abs(np.mean([row[0] for row in baseline.values()])-frozen['overall']['wins']['geometry_and_visual'])<.001
    for arm in ARMS:
        result=run['arms'][arm]
        trace=folder/f'{arm}_updates.jsonl'
        assert result['updates']==SHORT and sha(trace)==result['trace_sha256'] and all(result['recovery'].values())
        rows=[json.loads(line) for line in trace.read_text().splitlines()]
        assert len(rows)==SHORT and result['fingerprint']!=initial['fingerprint']
        for row,spec in zip(rows,p['matched_schedule'],strict=True):
            assert row['step']==spec['index']+1 and row['key']==spec['reference']['key']
            assert (row['auxiliary'] is None)==(spec['label'] is None)
            if arm=='matched_native':
                assert all(row[k]==spec['reference'][k] for k in ('key','action','video'))
                assert row['gradient'] is None
        if arm=='local_foreground':
            assert result['gradient']['video_lora_gradient']>0 and result['gradient']['only_current_visible_tokens_direct']
    native,foreground=(run['arms'][key]['validation'] for key in ARMS)
    assert [x['key'] for x in native['action']]==[x['key'] for x in foreground['action']]
    n,f=map(group,(native['boundaries'],foreground['boundaries']))
    assert n.keys()==f.keys()==baseline.keys()
    scores=[dict(episode=ep,native_rank=n[ep][0],foreground_rank=f[ep][0],
                 ranking_score_difference=float(f[ep][1]-n[ep][1])) for ep in sorted(n)]
    stats=boot_average(scores,('native_rank','foreground_rank','ranking_score_difference'),10_000,206)
    candidate=(stats['ranking_score_difference']['episode95'][1]<0 and foreground['action_mae']<=1.02*native['action_mae']
               and foreground['first_four']<=1.02*native['first_four'])
    report=dict(utc=now(),job=job,source_sha256=sha(path),plan=p['identity_sha256'],original_clean_only=True,
                updates_per_arm=SHORT,independent_pretrain_fit_reproduced=True,episode_paired=stats,
                action_mae=[native['action_mae'],foreground['action_mae']],
                early_four_mae=[native['first_four'],foreground['first_four']],
                nominate_for_direct_plus=candidate,policy_interface_unchanged=True,new_rollouts=0)
    write(BASE/'verified.json',report)
    print(report,flush=True)


if __name__=='__main__':
    run(sys.argv[1])
