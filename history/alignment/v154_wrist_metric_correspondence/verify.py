"""Verify completed matched updates, clean geometry decisions, and sampled actions."""

import json
from statistics import mean
import subprocess
import sys

from v33.common import ROOT, now, sha, write

from .prepare import BASE, PLAN, START, UPDATES, read


def audit(job):
    terminal=subprocess.check_output(['sacct','-X','-n','-P','-j',job,'-o','JobID,State,ExitCode,ElapsedRaw'],text=True).strip().split('|')
    assert terminal[:3]==[job,'COMPLETED','0:0']
    plan, lock=read(PLAN),read(BASE/'qualification_lock.json')
    assert all(sha(ROOT/k)==v for k,v in lock['sources'].items())
    where=BASE/f'GPU_{job}'
    receipt=read(where/'completed.json')
    assert receipt['job']==job and receipt['plan']==plan['identity_sha256'] and receipt['start']==START
    assert receipt['new_plus_rollouts']==receipt['shared_assets_written']==0
    summary={}
    for arm, result in receipt['armed_results'].items():
        logs=where/f'{arm}_updates.jsonl'
        assert sha(logs)==result['trace_sha256'] and all(result['checkpoint_exact'].values())
        trace=[json.loads(line) for line in logs.read_text().splitlines()]
        assert len(trace)==result['updates']==UPDATES
        for x,y in zip(trace,plan['schedule'],strict=True):
            window=y['window']; spec=f"episode{window['episode_index']}:frame{window['frame']}"
            assert x['key']==spec and x['step']==y['index']+1 and window['split']=='train'
            assert x['pairs']==(0 if y['track'] is None else len(y['track']['pairs']))
        assert sum(bool(x['pairs']) for x in trace)==result['labeled_updates']==UPDATES//4
        grads=[r['gradient'] for r in trace if r['gradient'] is not None]
        if arm=='metric_wrist':
            gradient,=grads
            assert gradient['video_lora_norm']>0 and gradient['current_wrist']>0 and gradient['other_direct_slots']==0
            assert gradient['past_detached'] and gradient['same_video_noise']
        else:
            assert not grads
        data=result['validation']; rows=data['geometry']; actions=data['actions']
        assert len(actions)==142 and len(rows)==plan['coverage']['validation']['episodes']
        ranks=[]
        for row, ref in zip(rows,plan['matching']['validation'],strict=True):
            assert row['episode']==ref['episode'] and row['task']==ref['task']
            assert row['query']==[v['current'] for v in ref['pairs']] and row['match']==[v['prior'] for v in ref['pairs']]
            assert all(1<=n<=196 for n in row['rank'])
            ranks.extend(row['rank'])
        s=dict(pairs=len(ranks),mean_rank=mean(ranks),top1=sum(n==1 for n in ranks),top5=sum(n<=5 for n in ranks),
               mean_track_loss=mean(r['mean_term'] for r in rows),mean_action_error=mean(r['mae'] for r in actions),
               first_four_action_error=mean(r['first_four'] for r in actions))
        assert s==data['summary']
        summary[arm]=s
    baseline,candidate=(summary[arm] for arm in ('native_matched','metric_wrist'))
    release=(candidate['mean_track_loss']<baseline['mean_track_loss'] and candidate['mean_rank']<baseline['mean_rank']
             and all(candidate[k]<=1.05*baseline[k] for k in ('mean_action_error','first_four_action_error')))
    output=BASE/'verified.json'
    assert not output.exists()
    write(output,dict(utc=now(),job=job,gpu_seconds=int(terminal[3]),summary=summary,qualification_passed=release,
                    source_sha256=sha(where/'completed.json'),plan=plan['identity_sha256'],updates_per_arm=UPDATES,new_plus=0))
    print(summary,'qualification_passed',release,flush=True)


if __name__=='__main__':
    audit(sys.argv[1])
