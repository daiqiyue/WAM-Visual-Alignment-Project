"""Conditional task-bootstrap of all fixed40 cases, only after all required evaluations complete."""
from pathlib import Path
import csv
import json
import numpy as np
from v33.common import ROOT,digest,now,sha,write
BASE=Path(__file__).resolve().parent

def main():
    plan=json.loads((BASE/'plan.json').read_text());assert plan['identity_sha256']==digest({k:v for k,v in plan.items() if k!='identity_sha256'})
    assert sha(__file__)==plan['source_script_sha256']
    sources={};arms={}
    for name,spec in plan['sources'].items():
        p=ROOT/spec['completion'];proof=json.loads(p.read_text());assert proof['status']=='completed'
        summary=Path(proof['summary']);assert sha(summary)==proof['summary_sha256']
        p=ROOT/spec['csv'];rows=list(csv.DictReader(p.open()));sources[str(p)]=sha(p);sources[str(summary)]=sha(summary)
        for source_arm,destination in spec['arms'].items():
            selected=[r for r in rows if r['arm']==source_arm]
            assert len(selected)==40 and len({r['case_id'] for r in selected})==40
            assert len({r['checkpoint_sha256'] for r in selected})==1
            arms[destination]={r['case_id']:r for r in selected}
    keys=set(next(iter(arms.values())))
    assert all(set(v)==keys for v in arms.values())
    cases=json.loads((ROOT/'alignment/v39/continuation_case_protocol.json').read_text())
    assert cases['case_list_sha256']==plan['case_list_sha256'] and set(c['case_id'] for c in cases['cases'])==keys
    reference={c['case_id']:c for c in cases['cases']}
    for arm,rows in arms.items():
        for key,row in rows.items():
            assert row['success'] in ['0','1']
            assert int(row['task_index'])==reference[key]['task_index'] and row['category']==reference[key]['category']
    groups=['Clean','Light Conditions','Background Textures','Sensor Noise','OOD']
    rates=[];comparisons=[]
    rng=np.random.default_rng(plan['bootstrap_seed']);resamples=rng.integers(0,10,size=(plan['bootstrap_draws'],10))
    for group in groups:
        selected=[key for key in sorted(keys) if (reference[key]['category']!='Clean' if group=='OOD' else reference[key]['category']==group)]
        assert len(selected)==(30 if group=='OOD' else 10)
        for arm,rows in arms.items():
            wins=sum(int(rows[key]['success']) for key in selected)
            rates.append(dict(arm=arm,category=group,successes=wins,trials=len(selected),success_percent=100*wins/len(selected)))
        for control,method in plan['matched_pairs']:
            by_task=[]
            for task in range(10):
                taskkeys=[key for key in selected if reference[key]['task_index']==task]
                assert len(taskkeys)==(3 if group=='OOD' else 1)
                by_task.append(np.mean([int(arms[method][key]['success'])-int(arms[control][key]['success']) for key in taskkeys]))
            boot=np.array(by_task)[resamples].mean(1)*100
            gains=[key for key in selected if int(arms[method][key]['success'])>int(arms[control][key]['success'])]
            losses=[key for key in selected if int(arms[method][key]['success'])<int(arms[control][key]['success'])]
            comparisons.append(dict(control=control,method=method,category=group,gains=gains,losses=losses,
                net=len(gains)-len(losses),effect_percentage_points=100*np.mean(by_task),conditional_task_bootstrap95_percentile=np.quantile(boot,[.025,.975]).tolist()))
    result=dict(status='completed',utc=now(),plan_sha256=plan['identity_sha256'],rates=rates,matched_comparisons=comparisons,
        sources_sha256=sources,training_seeds=1,independent_tasks=10,new_training_updates=0,new_GPU_compute=0,new_rollouts=0,
        interpretation=plan['limitations'])
    assert not (BASE/'result.json').exists();write(BASE/'result.json',result)
    with (BASE/'success_rates.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rates[0]));writer.writeheader();writer.writerows(rates)
    lines=['# 同案例20k：两种随机动作头的匹配对照','',
        '| 设置 | Clean | 光照 | 背景 | 传感器 | OOD |','|---|---|---|---|---|---|']
    for arm in arms:
        values=[next(r for r in rates if r['arm']==arm and r['category']==g) for g in groups]
        lines.append('|'+arm+'|'+'|'.join(f"{v['successes']}/{v['trials']} ({v['success_percent']:.1f}%)" for v in values)+'|')
    lines+=['','只有各自同结构Theia与控制的比较用于描述alignment差异。warm_reference仅作能力参考，其初始化、桥接结构、可训练范围不同，不是alignment-only因果比较。','']
    for p in comparisons:
        if p['category']=='OOD':lines.append(f"{p['method']} vs {p['control']}：新增成功{len(p['gains'])}，新增失败{len(p['losses'])}，净{p['net']:+d}/30；效应{p['effect_percentage_points']:+.2f}pp，条件任务bootstrap区间{p['conditional_task_bootstrap95_percentile']}。")
    lines+=['','一个训练seed和10个任务的已暴露Long视觉开发子集；区间只条件于这些固定策略/案例，不能外推训练seed稳定性、全LIBERO-Plus或未见final。clean下降导致的clean−OOD差距缩小不算目标达成。原始成功数、逐案例得失及全部类别均保存；不挑成功案例或依此改本轮已锁50k配置。','', '[全部证据](result.json)']
    (BASE/'findings.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'status':'completed','rates':rates,'OOD_pairs':[p for p in comparisons if p['category']=='OOD']},indent=2))
if __name__=='__main__':main()
