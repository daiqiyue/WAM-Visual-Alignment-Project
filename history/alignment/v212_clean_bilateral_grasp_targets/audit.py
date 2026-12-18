"""Verify separate CPU replay receipts and tabulate only credible clean contact labels."""

from collections import Counter,defaultdict
import subprocess
import sys

import numpy as np

from v33.common import ROOT,now,sha,write
from .labels import BASE,MAX_DELAY,MIN_DELAY,TRANSPORT_THRESHOLD,checked,read


def verify(array):
    p=checked()
    text=subprocess.check_output(['sacct','-X','-j',array,'-n','-P','-o','JobIDRaw,JobID,State,ExitCode,NodeList'],text=True)
    jobs={}
    for line in text.splitlines():
        raw,label,state,code,node=line.split('|')
        if label.startswith(array+'_'):
            assert (state,code)==('COMPLETED','0:0')
            jobs[int(label.split('_')[-1])]=raw,node
    assert set(jobs)==set(range(10))
    refs={}
    for task,file in p['labels'].items():
        r=read(file)
        refs[int(task)]={(row['episode'],row['frame'],row['object']) for row in r['rows'] if row['camera']=='wrist_image'}
    original={r['episode_index']:r for r in read(ROOT/'dataset_split_v3.json')['episodes']}
    outputs=defaultdict(list)
    rejected=defaultdict(Counter)
    sources={}
    candidates=set()
    coverage=defaultdict(set)
    for task,(job,node) in jobs.items():
        receipt=BASE/f'CPU_{job}_t{task:02d}'/'completed.json'
        r=read(receipt)
        sources[str(receipt)]=sha(receipt)
        assert (r['task'],r['job'],r['node'],r['plan'])==(task,job,node,p['identity_sha256'])
        assert r['original_clean_only'] and r['new_rgb_inputs']==r['policy_updates']==r['new_policy_rollouts']==0
        expected=p['expected_episodes'][str(task)]
        assert len({d['episode'] for d in r['episodes']})==len(r['episodes'])
        assert Counter(d['split'] for d in r['episodes'])==expected
        for episode in r['episodes']:
            k=episode['episode'];split=episode['split']
            assert original[k]['split']==split and original[k]['task_index']==task
            coverage[split].add(k)
            rejected[split].update({k:episode[k] for k in ('endpoint','bilateral','transport','registered','inside_mask')})
        assert sum(row['inside_mask'] for row in r['episodes'])==len(r['rows'])
        for e in r['rows']:
            n,t,s=(e[k] for k in ('episode','frame','object'))
            assert (n,t,s) in refs[task] and (n,t,s,e['event']) not in candidates
            candidates.add((n,t,s,e['event']))
            assert original[n]['split']==e['split'] and original[n]['task_index']==task
            assert MIN_DELAY<=e['event']-t<=MAX_DELAY and e['pose_all_verified']
            assert e['event']//8*8==e['verified_bracketing_frame_ids'][0]
            assert e['verified_bracketing_frame_ids'][1]-e['verified_bracketing_frame_ids'][0]==8
            assert e['transport_metres']>=TRANSPORT_THRESHOLD and e['bilateral_before_after'][:3]==[False]*3
            assert e['bilateral_before_after'][3] and sum(e['bilateral_before_after'][3:])>=2
            xy=np.asarray([e['left'],e['right']])
            assert np.isfinite(xy).all() and xy.min()>0 and xy.max()<1
            cells=np.stack(np.unravel_index(e['mask'][0],(14,14)),axis=-1)
            uv=np.floor(xy[:,::-1]*14).astype(int)
            assert np.max(np.abs(cells[None]-uv[:,None]).max(-1).min(-1))<=1
            outputs[e['split']].append(dict(e,task=task))
    assert not coverage['train'] & coverage['validation']
    stats={s:dict(replayed_episodes=len(coverage[s]),observed_events=dict(rejected[s]),
                  admitted_anchors=len(rows),unique_episodes=len({r['episode'] for r in rows}),
                  admitted_by_task=dict(Counter(str(r['task']) for r in rows))) for s,rows in outputs.items()}
    assert not (BASE/'verified.json').exists()
    write(BASE/'verified.json',dict(utc=now(),array=array,plan=p['identity_sha256'],original_clean_only=True,
                   stats=stats,sources=sources,rows=dict(outputs),new_rgb_inputs=0,new_rollouts=0,policy_updates=0))
    print(stats,flush=True)


if __name__=='__main__':
    verify(sys.argv[1])
