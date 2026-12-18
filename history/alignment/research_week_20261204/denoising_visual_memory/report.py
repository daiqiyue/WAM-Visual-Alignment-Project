import csv
import hashlib
import json
import sys
from pathlib import Path
from math import factorial
import numpy as np
HERE=Path(__file__).resolve().parent

def rows(path):
    with path.open() as f:return list(csv.DictReader(f))

def main(job):
    out=HERE/('GPU_'+job)
    receipt=json.loads((out/'completed.json').read_text())
    assert hashlib.sha256((out/'paired_scores.csv').read_bytes()).hexdigest()==receipt['scores']
    table=rows(out/'paired_scores.csv')
    keys=sorted(set(r['case'] for r in table));assert len(keys)==40
    lookup={(r['case'],int(r['mask'])):r for r in table};assert len(lookup)==640
    parts=rows(out/'step_contributions.csv')
    header=['# 背景在四步动作生成中的影响','',
        '20 个抓取前物理状态各配两种旧开发背景，共 40 对。每对使用同一姿态、指令和动作噪声。在指定采样步，将八个视觉读取层一起换成同状态的 clean 视频特征。全部使用背景与全部使用 clean 的两个端点在每一对都逐元素复现了原始八步动作。','',
        '| 指标 | 全背景误差 | 第一步贡献 | 第二步贡献 | 第三步贡献 | 第四步贡献 |',
        '|---|---:|---:|---:|---:|---:|']
    detail=[]
    for metric,name in [('joint','联合命令'),('grip_binary','夹爪开闭'),('grip_cont','阈值化前的夹爪'),('translation','平移'),('rotation','旋转')]:
        data=np.array([[float(lookup[c,i][metric]) for i in range(16)] for c in keys])
        shap=np.zeros((len(keys),4))
        for k in range(4):
            for m in range(16):
                if not m & (1<<k):
                    shap[:,k]+=factorial(m.bit_count())*factorial(3-m.bit_count())/24*(data[:,m]-data[:,m | (1<<k)])
        independent=np.array([float(r['contribution']) for r in parts if r['metric']==metric])
        np.testing.assert_allclose(independent,shap.mean(0))
        np.testing.assert_allclose(shap.sum(1),data[:,0],atol=1e-7)
        header.append('| '+name+' | '+f'{data[:,0].mean():.5f} | '+' | '.join(f'{v:.1%}' for v in shap.mean(0)/data[:,0].mean())+' |')
        for k in range(4):
            tasks=np.array([np.mean([shap[j,k] for j,c in enumerate(keys) if int(lookup[c,0]['task'])==t]) for t in range(10)])
            low,high=np.quantile(np.random.default_rng(702).choice(tasks,(20000,10)).mean(axis=1),[.025,.975])
            detail.append(dict(metric=metric,step=k+1,mean=shap[:,k].mean(),low=low,high=high,
                               beneficial_pairs=int((shap[:,k]>1e-10).sum()),harmful_pairs=int((shap[:,k]<-1e-10).sum())))
    with (out/'task_uncertainty.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(detail[0]));w.writeheader();w.writerows(detail)
    header+=['','贡献按全部 16 种采样路径的边际变化加权平均，并允许步间交互。百分比分母为该指标原生背景误差，四列相加为 100%。正值表示更接近同状态 clean 策略的输出。样本来自单一 checkpoint 的抓取前时段；此处没有调用专家策略或测量任务成功率。','',
             '[全部组合](subset_summary.csv) · [各步绝对贡献与单步替换](step_contributions.csv) · [十任务重采样区间](task_uncertainty.csv) · [逐物理案例](paired_scores.csv) · [阈值化前后的夹爪](gripper.csv)']
    (out/'findings.md').write_text('\n'.join(header)+'\n');print('\n'.join(header[:13]))
if __name__=='__main__':main(sys.argv[1])
