"""Audit original contact geometry and its incremental value conditional on the native plan."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from research_week_20261204.next_hand_supervision.run import ridge

HERE=Path(__file__).resolve().parent

def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def csvout(p,rows):
    with p.open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def main(geometry_job,action_job):
    actor=HERE.parent/'grasp_relative_commands'/('GPU_'+action_job)
    receipt=read(actor/'completed.json')
    assert all(sha(actor/f)==h for f,h in receipt['sources'].items())
    commands={(r['task'],r['episode']):r for r in read(actor/'clean_windows.json')}
    with (actor/'cases.csv').open() as f:
        prior={(int(r['task']),int(r['episode']),r['method']):float(r['translation_mae']) for r in csv.DictReader(f)}
    sums=[];errors=[];total_bytes=0;identities=set()
    for t in range(10):
        d=HERE/f'CPU_{geometry_job}_t{t}'
        r=read(d/'completed.json')
        assert r['task']==t and r['protocol']==sha(HERE/'protocol.md') and r['labels']==sha(d/'labels.json') and r['cases']==sha(d/'cases.csv')
        total_bytes+=r['original_bytes_read']
        with (d/'cases.csv').open() as f:sums.extend(csv.DictReader(f))
        label=read(d/'labels.json'); base=[]; response=[]; current=[]; contact=[]; tr=[]; ids=[]
        for l in label:
            k=(t,l['episode']);assert k not in identities;identities.add(k)
            w=commands[k]
            assert w['frame']==l['frame'] and w['frame']+16==l['contact'] and w['split']==l['split']
            np.testing.assert_array_equal(l['now'],w['state'][:3])
            np.testing.assert_array_equal(l['object_now'],w['positions']['oracle_body'])
            base.append(w['state']+w['native'])
            response.append(np.array(w['expert'])-w['native'])
            tr.append(w['split']=='train');ids.append(l['episode'])
            current.append(100*(np.array(l['object_now'])-l['now']))
            contact.append(100*(np.array(l['hand_at_contact'])-l['now']))
        base,y,tr=map(np.asarray,(base,response,tr))
        for m,delta in [('object_now',current),('hand_at_contact',contact)]:
            design=np.c_[base,delta]
            pred=ridge(design[tr],y[tr],design[~tr])
            for i,v in zip(np.flatnonzero(~tr),pred):
                error=np.abs(y[i]-v).mean()
                if m=='object_now':np.testing.assert_allclose(error,prior[t,ids[i],'oracle_body'],rtol=0,atol=1e-7)
                errors.append(dict(task=t,episode=ids[i],target=m,action_mae=error))
    assert identities==set(commands) and len(errors)==140
    out=HERE/('result_'+geometry_job+'_'+action_job);out.mkdir(exist_ok=True)
    csvout(out/'action_cases.csv',errors);csvout(out/'geometry_cases.csv',sums)
    vals={m:{k:np.mean([float(r[k]) for r in sums if r['model']==m]) for k in ('cm','xy_cm','vertical_cm')} for m in {r['model'] for r in sums}}
    avgs={m:np.mean([r['action_mae'] for r in errors if r['target']==m]) for m in ('object_now','hand_at_contact')}
    native=receipt['action_mae']['native']
    passed=avgs['hand_at_contact']<min(native,avgs['object_now'])
    diff=np.array([np.mean([r['action_mae'] for r in errors if r['task']==t and r['target']=='hand_at_contact'])-
                   np.mean([r['action_mae'] for r in errors if r['task']==t and r['target']=='object_now']) for t in range(10)])
    rng=np.random.default_rng(20261204)
    lo,hi=np.quantile(diff[rng.integers(10,size=(10000,10))].mean(1),[.025,.975])
    (out/'completed.json').write_text(json.dumps(dict(windows=378,validation=70,original_source_bytes=total_bytes,
        mean_errors_cm=vals,privileged_action_errors=avgs,native=native,future_target_qualified=bool(passed),
        paired_task_interval=[diff.mean(),lo,hi],no_new_policy_rollouts=True),indent=2))
    names={'task_mean':'任务平均接触位置','current_hand_plus_offset':'当前手 + 平均位移','object_center':'当前物体中心','object_plus_offset':'当前物体中心 + 平均接触偏移'}
    lines=['# 物体中心与真实抓取位置','',
           '按原始 clean 示范的时间轴读取首次稳定双指接触时的夹爪位置。每任务偏移只用训练示范拟合。308 条训练、70 条独立验证；每条的当前本体均匹配原始图像窗口。','',
           '| 接触位置预测 | 三维误差 cm | 水平误差 cm | 垂直误差 cm |','|---|---:|---:|---:|']
    for m,n in names.items():
        s=vals[m];lines.append(f"| {n} | {s['cm']:.2f} | {s['xy_cm']:.2f} | {s['vertical_cm']:.2f} |")
    lines+=['',f"四步平移动作 MAE：原生 {native:.6f}，读入当前真实物体中心 {avgs['object_now']:.6f}，读入 16 步后的真实接触手位置 {avgs['hand_at_contact']:.6f}。",
            f"后两者的等权任务配对差为 {diff.mean():+.6f} [{lo:+.6f}, {hi:+.6f}]。两个参考使用真实标签，均只作离线诊断。",
            '',('未来接触位置参考通过了预设动作条件。' if passed else '未来接触位置参考未通过预设动作条件。'),
            '','[逐示范动作误差](action_cases.csv) · [定位误差](geometry_cases.csv) · [来源核验](../source_check.md)']
    (out/'findings.md').write_text('\n'.join(lines)+'\n');print(out)
if __name__=='__main__':main(*sys.argv[1:])
