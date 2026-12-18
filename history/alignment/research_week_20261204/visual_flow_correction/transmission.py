"""Compare the nominal third Euler displacement with measured final physical-command changes."""
import csv
import numpy as np
from .fit import HERE,PRIOR,read,sha
from .sampling import body,infer

def main():
    fit=read(HERE/'fit/completed.json')
    with np.load(HERE/'fit/weights.npz') as f:weights=dict(f)
    assert sha(HERE/'fit/weights.npz')==fit['weights']
    source=read(PRIOR/'results/completed.json')['source']
    dev=HERE/'validation'
    assert sha(dev/'windows.csv')==read(dev/'completed.json')['results']
    with (dev/'windows.csv').open() as f:val={(int(r['episode']),int(r['frame']),r['arm']):r for r in csv.DictReader(f)}
    rows=[]
    for job in fit['sources']:
        d=HERE/('GPU_'+job);assert sha(d/'states.csv')==read(d/'completed.json')['file']
        table=np.loadtxt(d/'states.csv',delimiter=',')
        for task in np.unique(table[:,0]).astype(int):
            states=table[table[:,0]==task]
            path,=[p for p in source if p.endswith(f'/task_{task}.npz')]
            from pathlib import Path
            assert sha(Path(path))==source[path]
            with np.load(path) as f:selected=dict(f)
            for i,state in enumerate(states):
                t,ep,frame,block,tr=state[:5].astype(int)
                assert (ep,frame)==(selected['episode'][i],selected['frame'][i])
                if tr:continue
                x=body(t,selected['pose'][i],block,state[5:61])
                for arm in ('body','dino','shuffled'):
                    row=val[ep,frame,arm];correction=infer(weights,arm,x,selected['visual'][i])
                    nominal=.5*np.mean(np.abs(correction[:,:6]))
                    observed=(3*float(row['command_change'])-int(row['grip_flips'])/8)/2
                    assert observed>=-1e-12 and nominal>0
                    rows.append(dict(arm=arm,task=t,episode=ep,frame=frame,block=block,nominal_pre_bf16=nominal,
                        actual_final=observed,grip_flips=row['grip_flips']))
    assert len(rows)==630
    with (dev/'third_step_transmission.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
    text=['# 多少动作修正到达最终命令','','对独立 clean 验证中的 210 个窗口，复算第三步 Euler 更新中计划施加的六维连续位移，再与实际四步采样结束后的动作差比较。数值为归一化平移与旋转的平均绝对值。夹爪单列。','',
    '| 设置 | 第三步计划位移 | 最终测得位移 | 两项均值之比 | 最终夹爪翻转时点 / 1680 |','|---|---:|---:|---:|---:|']
    for arm in ('body','dino','shuffled'):
        rr=[r for r in rows if r['arm']==arm]
        nom=np.mean([r['nominal_pre_bf16'] for r in rr]);actual=np.mean([r['actual_final'] for r in rr])
        text.append(f"| {arm} | {nom:.6f} | {actual:.6f} | {actual/nom:.1%} | {sum(int(r['grip_flips']) for r in rr)} |")
    text+=['','第三步分母是运算精度转换前的名义位移；分子是末端经过原生第四步和动作裁剪后的实测差。这个比值合并了 BF16 运算、第四步的反馈和边界裁剪，无法单独归因给任何一项。','',
    '[逐窗重算](third_step_transmission.csv) · [真实末端采样](findings.md)']
    (dev/'transmission.md').write_text('\n'.join(text)+'\n');print('\n'.join(text[4:9]))
if __name__=='__main__':main()
