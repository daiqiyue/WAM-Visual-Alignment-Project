"""Compare all three learned selectors before actions or observed physics diverge."""
from pathlib import Path
import csv
import json
import numpy as np
from research_week_20261204.causal_approach.gate import read,sha,save_csv
from .model import ARMS

HERE=Path(__file__).resolve().parent
def main():
    dest=HERE/'development';p=read(dest/'completed.json')
    assert sha(dest/'rollouts.csv')==p['tables']['rollouts.csv']
    bycase={}
    for job in p['jobs']:
        group=read(HERE/('direct_'+job)/'completed.json')
        for r in group['rows']:bycase.setdefault(r['case'],{})[r['arm']]=r
    rows=[]
    for cid,arms in bycase.items():
        assert set(arms)==set(ARMS)
        triggers={r['trigger'] for r in arms.values()};assert len(triggers)==1
        d=arms['dino']
        for other in ('state_only','dino_shuffled','native'):
            ref=arms.get(other)
            base=dict(case=cid,category=d['category'],task=d['task'],ref=other,trigger=d['trigger'],compared_blocks=0,
                      first_different_block='',common_candidate_sets=True,translation=0.,rotation=0.,gripper_changed=0)
            if d['trigger'] is not None:
                if other=='native':
                    old=read(HERE.parents[1]/'v184_query_free_wrist_policy/development/summary.json')['rows']
                    ref_trial=next(r for r in old if r['case_id']==cid and r['arm']=='query_free_wrist_alignment')
                    trace=[json.loads(v) for v in (Path(ref_trial['metadata']).parent/'action_trace.jsonl').read_text().splitlines()]
                else:assert ref['trigger']==d['trigger']
                for j,event in enumerate(d['events']):
                    chosen=event['choice']
                    if other=='native':
                        assert event['candidate_hashes'][0]==trace[event['step']//8]['action_sha256']
                        second=0;command=np.asarray(event['native']);remaining=ref_trial['steps']-event['step']
                    else:
                        assert j<len(ref['events'])
                        e=ref['events'][j]
                        assert e['step']==event['step'] and e['candidate_hashes']==event['candidate_hashes']
                        second=e['choice'];command=np.asarray(e['emitted']);remaining=ref['steps']-event['step']
                    base['compared_blocks']+=1
                    # Compare only the common executed portion if a trial terminates mid-block.
                    n=min(8,d['steps']-event['step'],remaining)
                    assert n>0
                    delta=np.abs(np.asarray(event['emitted'])[:n]-command[:n])
                    if delta.any():
                        base.update(first_different_block=j,translation=delta[:,:3].mean(),rotation=delta[:,3:6].mean(),
                                    gripper_changed=int(bool(np.any(delta[:,6]))))
                        break
                    if n<8:break
            rows.append(base)
    assert len(rows)==120
    save_csv(dest/'same_state_choices.csv',rows)
    lines=['# 在轨迹分歧前比较完整动作','',
      '同一案例逐块核对三种已训练选择器的候选动作哈希及原生前缀。比较一直持续到首个实际动作差异或共同轨迹结束。以下数字按案例计数。','',
      '| 环境 | 对照 | 案例 | 实际命令分歧 | 首次分歧时夹爪也变 |','|---|---|---:|---:|---:|']
    for cat in ('Clean','OOD'):
        for m in ('native','state_only','dino_shuffled'):
            group=[r for r in rows if r['ref']==m and (r['category']=='Clean')==(cat=='Clean')]
            lines.append(f"| {cat} | {m} | {len(group)} | {sum(r['first_different_block']!='' for r in group)} | {sum(r['gripper_changed'] for r in group)} |")
    (dest/'same_state_choices.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))
if __name__=='__main__':main()
