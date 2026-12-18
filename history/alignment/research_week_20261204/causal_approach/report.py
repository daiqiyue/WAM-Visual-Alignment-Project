"""Reports preserve episode pairing and contact-absent trials."""
from pathlib import Path
import csv,json,sys
import numpy as np
from .gate import HERE,read,sha,save_csv

def data(p):
    with p.open() as f:return list(csv.DictReader(f))

def actions(job):
    d=HERE/('GPU_'+job);p=read(d/'completed.json')
    assert sha(d/'episodes.csv')==p['episodes_sha256'] and sha(d/'windows.csv')==p['rows_sha256']
    rows=data(d/'episodes.csv');win=data(d/'windows.csv');comparisons=[]
    for gate in ('clock','observed'):
        pairs={}
        for r in rows:
            if r['gate']==gate:pairs.setdefault((int(r['task']),int(r['episode'])),{})[r['method']]=float(r['mae'])
        for ref in ('native','state_only','dino_shuffled'):
            delta={k:s['dino']-s[ref] for k,s in pairs.items()}
            by=np.array([np.mean([v for (t,e),v in delta.items() if t==task]) for task in range(10)])
            limits=np.quantile(by[np.random.default_rng(20261204).integers(0,10,(10000,10))].mean(1),[.025,.975])
            comparisons.append(dict(gate=gate,ref=ref,mean=np.mean(list(delta.values())),task_equal=by.mean(),lo=limits[0],hi=limits[1],better=sum(v<0 for v in delta.values()),episodes=len(delta)))
    save_csv(d/'paired.csv',comparisons)
    by_block=[]
    for gate in ('clock','observed'):
        for block in range(3):
            for arm in ('native','state_only','dino','dino_shuffled'):
                vals=[float(r['error']) for r in win if (r['gate'],int(r['block']),r['method'])==(gate,block,arm)]
                by_block.append(dict(gate=gate,block=block,method=arm,n=len(vals),mae=np.mean(vals)))
    save_csv(d/'block.csv',by_block)
    lines=['# 三个实际触发窗口上的冻结动作验证','',
           f"70 条独立 clean 示范，两种时钟共涉及 {p['unique_windows']} 个不同的观察。相同观察下同时运行原生动作与三种固定校正。先按示范平均窗口误差，再跨示范平均。",'',
           '| 时机 | 原生 | 本体校正 | DINOv2 校正 | 错配教师 |','|---|---:|---:|---:|---:|']
    for gate,name in [('clock','固定三块'),('observed','观察触发三块')]:
        m=p['action_means'][gate];lines.append('| '+' | '.join([name,*[f'{m[k]:.6f}' for k in ('native','state_only','dino','dino_shuffled')]])+' |')
    lines+=['',('观察触发通过预定的动作条件。' if p['passes_action'] else '观察触发未通过预定的动作条件。'),
            '','[逐示范误差](episodes.csv) · [配对差和任务重采样区间](paired.csv) · [按第几个干预块拆分](block.csv)']
    (d/'findings.md').write_text('\n'.join(lines)+'\n')

def replays(job):
    d=HERE/('replay_'+job);rows=[]
    for t in range(10):
        task=d/f'task_{t:02d}';p=read(task/'completed.json')
        assert p['cases']==4 and p['physics_verified'] and sha(task/'scores.csv')==p['scores'] and sha(task/'sequence.csv')==p['sequence']
        rows.extend(data(task/'scores.csv'))
    assert len(rows)==80 and len({r['case'] for r in rows})==40
    save_csv(d/'cases.csv',rows)
    stats=[]
    for group in ('Clean','OOD','Background Textures','Light Conditions','Sensor Noise'):
        for m in ('clock','observed'):
            rr=[r for r in rows if r['method']==m and ((r['category']!='Clean') if group=='OOD' else r['category']==group)]
            present=[r for r in rr if r['contact']!=''];absent=[r for r in rr if r['contact']=='']
            missed=[float(r['pad_upper_cm']) for r in absent if r['pad_upper_cm']!='']
            stats.append(dict(group=group,method=m,n=len(rr),with_event=len(present),no_event=len(absent),
                hit=sum(int(r['hits']) for r in present),possible_windows=3*len(present),active_no_event=sum(r['trigger']!='' for r in absent),
                no_event_pad_upper_cm_when_fired=np.mean(missed) if missed else ''))
    save_csv(d/'summary.csv',stats)
    lines=['# 原生策略实际执行时的阶段识别','',
        '全部 40 条旧开发轨迹复现预热状态、完整执行及成败，另核对旧报告中干预周围四个物理检查点。门控仅收到观测本体和时间。两侧持续接触且随后移动的事件只在评分时判定。','',
        '| 场景 | 方法 | 有目标事件的轨迹 | 事件前窗口命中 | 无目标事件但仍触发 |',
        '|---|---|---:|---:|---:|']
    for s in stats:
        lines.append(f"| {s['group']} | {s['method']} | {s['with_event']}/{s['n']} | {s['hit']}/{s['possible_windows']} | {s['active_no_event']}/{s['no_event']} |")
    lines+=['','无事件表示本次原生策略没有产生预定的物理事件，触发本身是否有助于补救须由直接闭环判断。','',
            '[逐案例](cases.csv) · [无事件时指垫距离](summary.csv)']
    (d/'findings.md').write_text('\n'.join(lines)+'\n')
    (d/'completed.json').write_text(json.dumps(dict(verified_cases=40,new_rollouts=0,scores_sha256=sha(d/'cases.csv')),indent=2))
if __name__=='__main__':
    {'actions':actions,'replay':replays}[sys.argv[1]](sys.argv[2])
