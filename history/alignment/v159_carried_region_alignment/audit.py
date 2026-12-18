"""Verify matched real policy updates and the locked clean validation scopes."""

import json
from statistics import mean
import subprocess
import sys

from v33.common import digest, now, sha, write
from .qualify import ARMS, BASE, PLAN, STEPS, read


def audit(job):
    row = subprocess.check_output(['sacct','-X','-n','-P','-j',job,'-o','JobID,State,ExitCode,ElapsedRaw'], text=True).strip().split('|')
    assert row[:3] == [job,'COMPLETED','0:0']
    p = read(PLAN)
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert all(sha(k)==v for k,v in p['sources'].items()) and p['clean_only']
    out = BASE/f'GPU_{job}'
    path = out/'completed.json'
    finished = read(path)
    assert finished['job']==job and finished['plan']==p['identity_sha256']
    assert finished['updates_per_arm']==STEPS and finished['new_rollouts']==finished['shared_assets_created']==0
    assert finished['head_never_in_policy_input'] and finished['original_clean_only']
    initial = read(out/'initial.json')
    assert len(initial['calibration'])==8 and initial['scale']>0
    keys = [r['key'] for r in initial['validation']['rows']]
    geom = [r['key'] for r in initial['validation']['geometry']]
    assert len(set(keys))==142 and len(set(geom))==22 and len({k.split(':')[0] for k in keys})==71
    metrics = {}
    for name in ARMS:
        result = finished['results'][name]
        log = out/f'{name}.jsonl'
        assert result['updates']==STEPS and sha(log)==result['trace'] and all(result['restore'].values())
        trace = [json.loads(line) for line in log.read_text().splitlines()]
        assert len(trace)==STEPS
        for observed, scheduled in zip(trace,p['schedule'][:STEPS],strict=True):
            window = scheduled['window']
            assert window['split']=='train' and observed['key']==f"episode{window['episode_index']}:frame{window['frame']}"
            assert observed['step']==scheduled['index']+1
            assert (observed['focal_nll'] is None)==(scheduled['label'] is None)
        assert sum(r['focal_nll'] is not None for r in trace)==128
        gradient, = [r['gradient'] for r in trace if r['gradient'] is not None]
        assert gradient==result['gradient']
        assert (gradient['video_lora_gradient']>0)==(name=='aligned')
        assert gradient['direct_external_current_only']==(name=='aligned')
        v = result['validation']
        assert [r['key'] for r in v['rows']]==keys and [r['key'] for r in v['geometry']]==geom
        metric = {key:mean(r[key] for r in v['rows']) for key in ('mae','first_four')}
        metric['nll'] = mean(r['nll'] for r in v['geometry'])
        assert all(v[k]==m for k,m in metric.items())
        metrics[name] = metric
    paired = [a['nll']-b['nll'] for a,b in zip(finished['results']['aligned']['validation']['geometry'],
                                               finished['results']['detached']['validation']['geometry'],strict=True)]
    a,b = (metrics[arm] for arm in ARMS)
    qualified = b['nll']<a['nll'] and all(b[k]<=1.05*a[k] for k in ('mae','first_four'))
    verified = BASE/'verified.json'
    assert not verified.exists()
    write(verified,dict(utc=now(),job=job,gpu_seconds=int(row[3]),metrics=metrics,qualification_passed=qualified,
                        improves_geometry_episodes=sum(x<0 for x in paired),windows=142,region_episodes=22,
                        source_sha256=sha(path),same_clean_windows=True,new_rollouts=0))
    print(metrics,qualified,flush=True)


if __name__=='__main__':
    audit(sys.argv[1])
