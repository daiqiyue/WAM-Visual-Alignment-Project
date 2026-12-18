"""Audit real executed command packets and paired task outcomes for all arms."""
from pathlib import Path
import json
import sys
import numpy as np
from research_week_20261204.causal_approach.gate import read,sha,save_csv
from .model import ARMS,OFFSETS

HERE=Path(__file__).resolve().parent
W=HERE.parent
def main(jobs):
    cases={c['case_id']:c for c in read(W/'motion_direct/lock.json')['cases']}
    old={r['case_id']:r for r in read(W.parents[0]/'v184_query_free_wrist_policy/development/summary.json')['rows'] if r['arm']=='query_free_wrist_alignment'}
    weights=read(HERE/'results/completed.json')['weights']
    paired={};rows=[];events=[];peak=[];latencies=[]
    for job in jobs:
        src=HERE/('direct_'+job)
        p=read(src/'completed.json')
        assert p['lock']==sha(HERE/'lock.json') and p['weights']==weights and len(p['rows'])==p['new_rollouts']==30
        for r in p['rows']:
            cid,arm=r['case'],r['arm'];folder=src/arm/cid
            assert read(folder/'verified.json')==r and cases[cid]['category']==r['category'] and arm in ARMS
            assert sha(folder/'metadata.json')==r['metadata'] and sha(folder/'actions.npy')==r['actions']
            metadata=read(folder/'metadata.json');actions=np.load(folder/'actions.npy')
            assert metadata['status']=='completed' and metadata['reset_and_all_chunk_seeds_verified'] and int(metadata['success'])==r['success']
            assert len(actions)==r['steps'] and r['reference']==old[cid]['metadata_sha256'] and r['native_success']==int(old[cid]['success'])
            assert read(folder/'reset.json')['counter']==0
            oldloc=Path(old[cid]['metadata']).parent
            native=np.load(oldloc/'actions.npy');prefix=r['prefix']
            np.testing.assert_array_equal(actions[:prefix],native[:prefix])
            scores=paired.setdefault(cid,{'native':r['native_success']});assert arm not in scores
            scores[arm]=r['success']
            peak.append(metadata.get('peak_allocated_bytes',0))
            trace=[json.loads(l) for l in (folder/'action_trace.jsonl').read_text().splitlines()]
            assert len(trace)==(len(actions)+7)//8
            times=[];changes=[]
            for j,event in enumerate(r['events']):
                step=event['step'];i=event['choice'];n=min(8,len(actions)-step)
                assert j==event['block'] and step==r['trigger']+8*j
                assert event['command_sha256']==event['candidate_hashes'][i]==trace[step//8]['action_sha256']
                assert event['selected_action_seed']==8+step//8+OFFSETS[i]
                actual=np.asarray(event['emitted'][:n]);original=np.asarray(event['native'][:n])
                np.testing.assert_array_equal(actions[step:step+n,:6],actual[:,:6])
                np.testing.assert_array_equal(actions[step:step+n,6],np.where(actual[:,6]<.5,1,-1))
                d=np.abs(actual-original)
                times.append(event['seconds']);latencies.append((arm,event['seconds']));changes.append(i!=0)
                events.append(dict(case=cid,method=arm,block=j,step=step,actual_steps=n,choice=i,
                    translation_change=d[:,:3].mean(),rotation_change=d[:,3:6].mean(),gripper_changed=int(np.any(d[:,6])),
                    selected_seed=event['selected_action_seed'],seconds=event['seconds']))
            rows.append(dict(case=cid,task=r['task'],category=r['category'],arm=arm,success=r['success'],native=scores['native'],
                             steps=len(actions),end=r['end'],trigger=r['trigger'],first_command_change=r['first_change'],verified_prefix=prefix,
                             active_blocks=len(times),nonzero_selections=sum(changes),metadata=str(folder/'metadata.json')))
    assert set(paired)==set(cases) and len(rows)==120 and all(set(s)=={'native',*ARMS} for s in paired.values())
    out=HERE/'development';out.mkdir()
    save_csv(out/'rollouts.csv',rows);save_csv(out/'events.csv',events)
    results=[]
    for c in ('Clean','Light Conditions','Background Textures','Sensor Noise','OOD'):
        ids=[cid for cid in cases if (cases[cid]['category']!='Clean' if c=='OOD' else cases[cid]['category']==c)]
        for m in ('native','state_only','dino_shuffled'):
            difference={k:paired[k]['dino']-paired[k][m] for k in ids}
            eq=np.array([np.mean([v for k,v in difference.items() if cases[k]['task_index']==t]) for t in range(10)])
            lo,hi=np.quantile(np.random.default_rng(777).choice(eq,(20000,10)).mean(1),[.025,.975])
            results.append(dict(suite=c,ref=m,n=len(ids),dino=sum(paired[k]['dino'] for k in ids),reference=sum(paired[k][m] for k in ids),
                         gains=' '.join(k for k,v in difference.items() if v==1),losses=' '.join(k for k,v in difference.items() if v==-1),
                         diff_pp=100*eq.mean(),task_low_pp=100*lo,task_high_pp=100*hi))
    save_csv(out/'paired.csv',results)
    by_arm={}
    for arm in ARMS:
        group=[r for r in rows if r['arm']==arm];ee=[e for e in events if e['method']==arm]
        by_arm[arm]=dict(rollouts=len(group),ever_activated=sum(r['active_blocks']>0 for r in group),
            changed_trajectory=sum(r['first_command_change'] is not None for r in group),
            candidates_selected=sum(r['nonzero_selections'] for r in group),active_blocks=len(ee),gripper_changes=sum(e['gripper_changed'] for e in ee),
            median_active_seconds=float(np.median([e['seconds'] for e in ee])))
    (out/'completed.json').write_text(json.dumps(dict(new_rollouts=120,reused_native=40,jobs=jobs,arms=by_arm,
              tables={n:sha(out/n) for n in ('rollouts.csv','events.csv','paired.csv')},weights=weights),indent=2))
    lines=['# 完整动作选择的直接开发评测','','同一 40 个既有物理开局。三个选择器各实际执行 40 次。原生对照复用同一权重、同一案例的 40 条已核验轨迹。','',
           '| 场景 | 原生 | 仅本体和候选 | DINOv2 | 错配 DINOv2 |','|---|---:|---:|---:|---:|']
    for c in ('Clean','Light Conditions','Background Textures','Sensor Noise','OOD'):
        r={v['ref']:v for v in results if v['suite']==c}
        lines.append('| '+' | '.join([c,*[f"{val}/{r['native']['n']}" for val in [r['native']['reference'],r['state_only']['reference'],r['native']['dino'],r['dino_shuffled']['reference']]]])+' |')
    lines+=['','[逐次实际结果](rollouts.csv) · [逐案例转成败与按任务重采样区间](paired.csv) · [实际候选与动作变化](events.csv) · [离线拟合](../results/findings.md)']
    (out/'findings.md').write_text('\n'.join(lines)+'\n');print('\n'.join(lines))
if __name__=='__main__':main(sys.argv[1:])
