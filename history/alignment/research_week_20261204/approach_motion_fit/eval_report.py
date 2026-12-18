"""Summarize every locked direct episode without counting cached native trials twice."""
import sys
import numpy as np
from .fit import HERE,read,sha,save_csv

def main(jobs):
    cases={c['case_id']:c for c in read(HERE.parent/'motion_direct/lock.json')['cases']}
    observations={}
    rows=[]
    for j in jobs:
        folder=HERE/('direct_'+j)
        p=read(folder/'completed.json')
        assert p['weights']==read(HERE/'results/completed.json')['checkpoint'] and p['protocol']==sha(HERE/'control_protocol.md')
        for r in p['rows']:
            case,arm=r['case'],r['arm']
            assert r==read(folder/arm/case/'verified.json') and r['category']==cases[case]['category']
            loc=folder/arm/case
            assert r['metadata']==sha(loc/'metadata.json') and r['actions']==sha(loc/'actions.npy')
            meta=read(loc/'metadata.json')
            assert meta['status']=='completed' and meta['reset_and_all_chunk_seeds_verified'] and int(meta['success'])==r['success']
            scores=observations.setdefault(case,{'native':r['native_success']})
            assert arm not in scores and scores['native']==r['native_success']
            scores[arm]=r['success']
            changes=[]
            for event in r['interventions']:
                n=min(4,r['steps']-event['step'])
                changes.extend(np.abs(np.asarray(event['emitted'])[:n]-np.asarray(event['native'])[:n]).flatten())
            rows.append(dict(case=case,method=arm,task=r['task'],category=r['category'],success=r['success'],
                    native=r['native_success'],steps=r['steps'],end=r['end'],trigger=r['trigger'],blocks=len(r['interventions']),
                    mean_abs_actual_translation_change=np.mean(changes) if changes else 0,
                    added_seconds=sum(v['added_seconds'] for v in r['interventions']),metadata=str(loc/'metadata.json')))
    assert len(rows)==120 and set(observations)==set(cases) and all(len(v)==4 for v in observations.values())
    dest=HERE/'development'
    dest.mkdir()
    save_csv(dest/'rollouts.csv',rows)
    comparisons=[]
    for c in ('Clean','Light Conditions','Background Textures','Sensor Noise','OOD'):
        selected={k:v for k,v in observations.items() if (cases[k]['category']!='Clean' if c=='OOD' else cases[k]['category']==c)}
        for arm in ('native','state_only','dino_shuffled'):
            changes={k:v['dino']-v[arm] for k,v in selected.items()}
            by=np.array([np.mean([d for k,d in changes.items() if cases[k]['task_index']==t]) for t in range(10)])
            ci=np.quantile(np.random.default_rng(777).choice(by,(20000,10)).mean(1),[.025,.975])
            comparisons.append(dict(category=c,reference=arm,count=len(selected),dino_success=sum(v['dino'] for v in selected.values()),
                    reference_success=sum(v[arm] for v in selected.values()),gain=' '.join(k for k,v in changes.items() if v==1),
                    loss=' '.join(k for k,v in changes.items() if v==-1),task_ci_low=ci[0],task_ci_high=ci[1]))
    save_csv(dest/'comparisons.csv',comparisons)
    note=['# 三阶段视觉动作校正的直接开发评测','','既有 40 个原生开局，新增三组各 40 次独立执行。','',
          '| 环境 | 原生 | 仅本体 | DINOv2 定位 | 错配 DINOv2 |','|---|---:|---:|---:|---:|']
    for c in ('Clean','Light Conditions','Background Textures','Sensor Noise','OOD'):
        rr={r['reference']:r for r in comparisons if r['category']==c}
        note.append('| '+' | '.join([c,*[f"{v}/{rr['native']['count']}" for v in (rr['native']['reference_success'],
             rr['state_only']['reference_success'],rr['native']['dino_success'],rr['dino_shuffled']['reference_success'])]])+' |')
    note+=['','[120 条实际执行](rollouts.csv) · [全部配对得失](comparisons.csv)']
    (dest/'findings.md').write_text('\n'.join(note)+'\n')
    print('\n'.join(note))
if __name__=='__main__':main(sys.argv[1:])
