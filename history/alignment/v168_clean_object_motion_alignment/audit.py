"""Check a real matched object-motion alignment run and its fixed admission rule."""

from collections import defaultdict
import json
from statistics import mean
import subprocess
import sys

from v33.common import now, sha, write
from v166_clean_object_motion_readout.audit import interval
from .qualify import ARMS, BASE, PLAN, STEPS, read


def split_errors(record):
    values={True:defaultdict(list),False:defaultdict(list)}
    for row in record['motion']:
        values[row['moves']][row['window']['episode_index']].append(row['error'])
    return {label:{ep:mean(xs) for ep,xs in xs_by_episode.items()} for label,xs_by_episode in values.items()}


def audit(job):
    actual=subprocess.check_output(['sacct','-X','-n','-P','-j',job,'-o','JobID,State,ExitCode,ElapsedRaw'],text=True).strip().split('|')
    assert actual[:3]==[job,'COMPLETED','0:0']
    p=read(PLAN); out=BASE/f'GPU_{job}'; source=out/'completed.json'; results=read(source)
    assert results['job']==job and results['plan']==p['identity_sha256'] and all(sha(f)==h for f,h in p['sources'].items())
    assert results['only_original_clean'] and results['teacher_never_in_policy'] and results['new_rollouts']==results['shared_writes']==0
    initial=read(out/'initial.json')['validation']
    expected_keys=[(r['window'],r['object'],r['moves']) for r in initial['motion']]
    errors={}; metrics={}
    for arm in ARMS:
        record=results['results'][arm];trace=out/f'{arm}.jsonl'
        assert sha(trace)==record['trace_sha256'] and record['updates']==STEPS and all(record['recovery'].values())
        history=[json.loads(line) for line in trace.read_text().splitlines()];assert len(history)==STEPS
        for r,ref in zip(history,p['schedule'][:STEPS],strict=True):
            assert r['step']==ref['index']+1 and r['key']==ref['reference']['key'] and (r['auxiliary'] is None)==(ref['label'] is None)
            if arm=='matched_native':assert {k:r[k] for k in ('key','action','video')}==ref['reference']
        assert sum(r['auxiliary'] is not None for r in history)==STEPS//4
        observed=[r['gradient'] for r in history if r['gradient'] is not None]
        assert observed==([] if arm=='matched_native' else [record['gradient']])
        if observed:assert observed[0]['only_current_visible_tokens_direct'] and observed[0]['video_lora_gradient']>0
        v=record['validation']
        assert [r['key'] for r in v['action']]==[r['key'] for r in initial['action']] and len(v['action'])==142
        assert [(r['window'],r['object'],r['moves']) for r in v['motion']]==expected_keys
        errors[arm]=split_errors(v)
        metrics[arm]=dict(moving=mean(errors[arm][True].values()),still=mean(errors[arm][False].values()),
                          action_mae=mean(r['mae'] for r in v['action']),first_four=mean(r['first_four'] for r in v['action']))
    ref,candidate=(metrics[a] for a in ARMS)
    deltas={phase:[errors['object_motion'][phase][k]-v for k,v in errors['matched_native'][phase].items()] for phase in (True,False)}
    qualified=candidate['moving']<ref['moving'] and all(candidate[k]<=1.05*ref[k] for k in ('still','action_mae','first_four'))
    result=dict(utc=now(),job=job,elapsed_gpu_seconds=int(actual[3]),metrics=metrics,
                paired_episode_motion_95_m=interval(deltas[True]),paired_episode_still_95_m=interval(deltas[False]),
                qualified=qualified,original_clean_only=True,no_new_rollouts=True,source_sha256=sha(source))
    dest=BASE/'verified.json';assert not dest.exists();write(dest,result);print(result,flush=True)


if __name__=='__main__':
    audit(sys.argv[1])
