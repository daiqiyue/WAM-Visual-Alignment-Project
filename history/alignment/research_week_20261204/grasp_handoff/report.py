import csv,json
from pathlib import Path
import numpy as np
from .model import HERE,read,sha
from .check_report import confusion

def main():
    jobs=read(HERE/'jobs.json');cp=HERE/f"CPU_{jobs['clean']}";rp=HERE/f"replay_{jobs['physics_for_report']}"
    clean=read(cp/'verified.json')
    replay={r['case']:r for t in range(10) for r in read(rp/f'task_{t}'/'records.json')}
    raw_dir=HERE/f"replay_{jobs['physics']}"
    raw={r['case']:r for t in range(10) for r in read(raw_dir/f'task_{t}'/'records.json')}
    assert len(replay)==40 and replay.keys()==raw.keys()
    data={};assets={};width_errors=[];raw_errors=[];width_margins=[]
    for c, actual in replay.items():
        previous = raw[c]
        assert {k: v for k, v in actual.items() if k != 'checks'} == {
            k: v for k, v in previous.items() if k != 'checks'}
        assert len(actual['checks']) == len(previous['checks'])
        for a, p in zip(actual['checks'], previous['checks']):
            assert {k: v for k, v in a.items() if k != 'live'} == {
                k: v for k, v in p.items() if k != 'live'}
    for job_id in jobs['direct']:
        p=HERE/f'direct_{job_id}/completed.json'
        job=read(p);assert int(job['job'])==job_id and job['lock']==sha(HERE/'development_lock.json')
        for v in job['rows']:
            c=v['case'];a=v['arm'];d=p.parent/a/c
            assert read(d/'verified.json')==v
            for name,k in [('actions.npy','actions'),('initial_sim_state.npy','initial'),('metadata.json','metadata')]:
                f=d/name;assert sha(f)==v[k]
                if name.endswith('.npy'):assets[str(f)]=v[k]
            m=read(d/'metadata.json')
            assert m['status']=='completed' and bool(m['success'])==bool(v['success']) and m['steps']==v['steps']
            ref=replay[c];assert v['base']==ref['base'] and v['base_actions']==ref['actions'] and v['source']==ref['source']
            expected=next((k for k in ref['checks'] if a=='scheduled' or k['narrow']),None)
            assert v['handoff']==(expected['k'] if expected else None),(a,c,expected,v['handoff'])
            used=[q for q in ref['checks'] if expected is None or q['k']<=expected['k']]
            assert len(used)==len(v['checks'])
            for recorded,actual,raw_check in zip(used,v['checks'],raw[c]['checks']):
                assert recorded['k']==actual['k'] and recorded['target']==actual['target']
                assert recorded['threshold']==actual['threshold']
                assert recorded['narrow']==actual['narrow']
                width_errors.append(abs(recorded['live']-actual['live']))
                raw_errors.append(abs(raw_check['live']-actual['live']))
                width_margins.append(min(abs(recorded['live']-recorded['threshold']),
                                         abs(actual['live']-actual['threshold'])))
            assert (c,a) not in data
            data[c,a]=v
    assert len(data)==80 and len(assets)==160
    table=[];out=HERE/'results';out.mkdir(exist_ok=True)
    for c,ref in sorted(replay.items()):
        s=data[c,'selective'];t=data[c,'scheduled']
        assert s['initial']==t['initial']
        # The live controller observes the same width until the scheduled switch.
        shared_checks=min(len(s['checks']),len(t['checks']))
        assert s['checks'][:shared_checks]==t['checks'][:shared_checks]
        if s['handoff']==t['handoff']:
            assert s['actions']==t['actions'] and s['success']==t['success']
        selected=next((q for q in ref['checks'] if q['narrow']),None)
        table.append(dict(case=c,task=s['task'],category=s['category'],source=s['source'],native=s['native'],base=s['base'],
            selective=s['success'],scheduled=t['success'],selective_step=s['handoff'],scheduled_step=t['handoff'],checks=len(ref['checks']),
            flag_contact=None if selected is None else selected['recent'],flag_prior_contact=None if selected is None else selected['ever']))
    with (out/'cases.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
    scores={};diagnosis={}
    for cat in ('Clean','Light Conditions','Background Textures','Sensor Noise','OOD'):
        q=[r for r in table if (r['category']!='Clean' if cat=='OOD' else r['category']==cat)]
        scores[cat]=dict(n=len(q),**{a:sum(r[a] for r in q) for a in ('native','base','scheduled','selective')},
            **{a+'_trigger':sum(r[a+'_step'] is not None for r in q) for a in ('scheduled','selective')},
            wins=[r['case'] for r in q if r['selective']>r['base']],losses=[r['case'] for r in q if r['selective']<r['base']])
        checks=[v for r in q for v in replay[r['case']]['checks']]
        first=[next(v for v in replay[r['case']]['checks'] if v['narrow']) for r in q if r['selective_step'] is not None]
        diagnosis[cat]=dict(all_checks=confusion(checks),first_flags=confusion(first))
    d=scores['OOD'];expand=scores['Clean']['selective']>=9 and d['selective']>=24 and d['selective']>max(d['base'],d['scheduled'])
    width_audit=dict(replay_job=jobs['physics_for_report'],paired_values=len(width_errors),
                     max_abs_diff_m=max(width_errors), raw_physics_job=jobs['physics'],
                     raw_physics_max_abs_diff_m=max(raw_errors), minimum_threshold_margin_m=min(width_margins),
                     identical_threshold_decisions=True)
    assert max(width_errors)==0 and max(raw_errors)<min(width_margins), width_audit
    info=dict(scores=scores,expand=expand,diagnosis=diagnosis,width_audit=width_audit,
              cases=sha(out/'cases.csv'),assets=assets)
    (out/'verified.json').write_text(json.dumps(info,indent=2))
    lines=['# 抓取后根据夹爪开度接管','',
        '使用 308 条 clean 训练示范，按实际抓取成功的来源示范设置检查时刻。估计空闭合参照，按来源示范开度判断是否提前交给原生 v184。无新增动作头参数，原 DINOv2 场景策略、控制预算和扰动清单固定。真值只用于事后复核。','',
        '| 场景 | 原生 v184 | 原场景策略 | 到时就接管 | 仅过窄时接管 | 过窄触发 |','|---|---:|---:|---:|---:|---:|']
    for cat,v in scores.items():
        lines.append('| '+' | '.join([cat]+[f"{v[a]}/{v['n']}" for a in ('native','base','scheduled','selective','selective_trigger')])+' |')
    lines+=['','独立 clean 示范的 70 个开局完整重放，全部原动作哈希和任务结果一致。用检查前最近八步中至少连续三步双指同时接触该目标，作为当时抓住的物理参照。不同检查点并非独立示范。同一开局只计算首次报警时，结果如下。','',
        '| 来源 | 报警且缺接触 | 报警但有接触 | 全部实际检查中漏报的缺接触数 |','|---|---:|---:|---:|']
    for label,f,g in [('70 个 clean 示范开局',clean['first_flags'],clean['per_check'])]+[(cat,diagnosis[cat]['first_flags'],diagnosis[cat]['all_checks']) for cat in ('Clean','OOD')]:
        lines.append(f"| {label} | {f['flag_missing']} | {f['flag_held']} | {g['clear_missing']} |")
    for cat in ('Clean','OOD'):
        v=scores[cat];lines.append(f"\n{cat} 对原场景策略，新增成功 {v['wins']}，失去成功 {v['losses']}。")
    lines+=['', f"两臂在接管前重合的在线读数逐值一致；独立重放以控制器返回的观测复算 {len(width_errors)} 项开度，均与在线执行逐值相同。直接读模拟器关节位置时最大差 {max(raw_errors)*1000:.4f} 毫米，接管判定、接触标签与最终任务结果相同。",
        '', '两种接管策略各运行全部 40 个预先固定的开发开局，原生和原场景策略分母复用。同一任务的视觉条件共享一个物理初态。这批开发案例已暴露。预设扩展门槛结果为 '+str(expand)+'。','',
        '[直接逐例结果](cases.csv) · [完整计数与文件校验](verified.json) · [独立 clean 检查](../CPU_'+str(jobs['clean'])+'/checks.csv) · [实验协议](../protocol.md)']
    (out/'findings.md').write_text('\n'.join(lines)+'\n')
    print(scores,expand)
if __name__=='__main__':main()
