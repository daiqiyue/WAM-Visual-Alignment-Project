"""Verify completed direct physical rollouts and pair all arms by locked case."""
import csv
import json
import sys
from collections import Counter
from pathlib import Path
import numpy as np
from research_week_20261204.next_hand_supervision.run import read,digest,save_csv

HERE=Path(__file__).resolve().parent
ARMS=('state_only','dino','dino_shuffled')

def main(jobs):
    plan=read(HERE/'lock.json')
    cases={c['case_id']:c for c in plan['cases']}
    paired={};rows=[]
    for job in jobs:
        d=HERE/('GPU_'+job);s=read(d/'completed.json')
        assert s['lock']==digest(HERE/'lock.json') and len(s['rows'])==s['new_rollouts']==30
        for r in s['rows']:
            arm,cid=r['arm'],r['case'];dest=d/arm/cid
            assert r==read(dest/'verified.json') and r['category']==cases[cid]['category']
            assert digest(dest/'actions.npy')==r['actions_sha256'] and digest(dest/'metadata.json')==r['metadata_sha256']
            meta=read(dest/'metadata.json')
            assert meta['status']=='completed' and meta['reset_and_all_chunk_seeds_verified'] and int(meta['success'])==r['success']
            p=paired.setdefault(cid,dict(native=r['native_success']))
            assert p['native']==r['native_success'] and arm not in p
            p[arm]=r['success']
            v=r['intervention'] or {}
            rows.append(dict(case=cid,task=r['task'],category=r['category'],arm=arm,success=r['success'],native=p['native'],
                             steps=r['steps'],end=r['end'],trigger=v.get('step',''),change=v.get('mean_abs_delta',''),
                             clips=v.get('clipped',''),added_seconds=v.get('added_seconds',''),job=job,metadata=str(dest/'metadata.json')))
    assert set(paired)==set(cases) and len(rows)==120 and all(set(q)=={'native',*ARMS} for q in paired.values())
    summary=[]
    for category in ('Clean','Light Conditions','Background Textures','Sensor Noise','combined OOD'):
        subset=[(cid,r) for cid,r in paired.items() if (cases[cid]['category']!='Clean' if category=='combined OOD' else cases[cid]['category']==category)]
        for ref in ('native','state_only','dino_shuffled'):
            by_task={};wins=[];losses=[]
            for cid,r in subset:
                delta=r['dino']-r[ref];by_task.setdefault(cases[cid]['task_index'],[]).append(delta)
                if delta>0:wins.append(cid)
                if delta<0:losses.append(cid)
            d=np.array([np.mean(v) for _,v in sorted(by_task.items())]);assert len(d)==10
            rng=np.random.default_rng(20261204);ci=100*np.quantile(d[rng.integers(10,size=(10000,10))].mean(1),[.025,.975])
            summary.append(dict(category=category,ref=ref,n=len(subset),dino=sum(r['dino'] for _,r in subset),ref_count=sum(r[ref] for _,r in subset),
                                wins=' '.join(wins),losses=' '.join(losses),paired_pp=100*d.mean(),low=ci[0],high=ci[1]))
    out=HERE/'result';out.mkdir(exist_ok=True);save_csv(out/'cases.csv',rows);save_csv(out/'comparisons.csv',summary)
    lines=['# 八步手位移校准的直接开发闭环','',
       '固定 40 个已暴露开发案例，三组各新增 40 条实际 rollout。原生的 40 条历史完整轨迹复用。每次使用同一 v184，按仅由 clean 训练确定的时钟改变一个动作块的四步平移。','',
       '| 场景 | 原生 | 仅本体与原生动作 | DINOv2 | 错配 DINOv2 |','|---|---:|---:|---:|---:|']
    for category in ('Clean','Light Conditions','Background Textures','Sensor Noise','combined OOD'):
        v={r['ref']:r for r in summary if r['category']==category};n=v['native']['n']
        scores=[v['native']['ref_count'],v['state_only']['ref_count'],v['native']['dino'],v['dino_shuffled']['ref_count']]
        lines.append('| '+' | '.join([category,*[f'{x}/{n}' for x in scores]])+' |')
    lines+=['','逐案例对比包含新增成功、失去成功及等权任务重采样区间。动作变化是相同物理起点、相同前缀和种子规则下的一次干预；此后各策略重新观察、规划，物理状态可以分歧。',
            '','[逐次真实执行](cases.csv) · [配对结果](comparisons.csv) · [锁定协议](../protocol.md)']
    (out/'findings.md').write_text('\n'.join(lines)+'\n')
    (out/'completed.json').write_text(json.dumps(dict(new_rollouts=120,reused_native=40,jobs=jobs,
       changed_blocks=sum(r['trigger']!='' for r in rows),actual_output_clips=sum(int(r['clips'] or 0) for r in rows),
       categories=dict(Counter(r['category'] for r in rows)),sources={p.name:digest(p) for p in [out/'cases.csv',out/'comparisons.csv']}),
       indent=2))
if __name__=='__main__':main(sys.argv[1:])
