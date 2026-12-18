"""Measure which clean-policy command components exist in the finite background pool."""
from pathlib import Path
import sys
import numpy as np
from .fit import HERE,read,sha,save_csv
from .model import distance

def main(job):
    root=HERE/('GPU_'+job);sources={}
    for suite in ('plus','clean'):
        p=root/(suite+'_measurements.npz');r=read(root/(suite+'_receipt.json'));assert sha(p)==r['sha256']
        with np.load(p) as z:sources[suite]={a['case']:(a,z['draws'][i]) for i,a in enumerate(r['items'])}
    rows=[]
    for cid,(r,ood) in sources['plus'].items():
        c,base=sources['clean'][r['parent']];assert r['physics']==c['physics'] and r['pose']==c['pose']
        ref=base[0]
        delta=np.abs(ood-ref)
        native=distance(ood[0],ref)
        stepdist=(delta[:,:,:3].mean(2)+delta[:,:,3:6].mean(2)+delta[:,:,6])/3
        lower=delta.min(axis=0)
        comp=(lower[:,:3].mean()+lower[:,3:6].mean()+lower[:,6].mean())/3
        rows.append(dict(case=cid,parent=r['parent'],task=r['task'],native=native,
              packet=distance(ood,ref).min(),any_step=stepdist.min(0).mean(),any_coordinate=comp,
              native_wrong_grip=int(np.count_nonzero(delta[0,:,6])),absent_grip=int(np.count_nonzero(lower[:,6])),
              gripper_varies=bool(np.any(ood[:,:,6]!=ood[0,:,6])),exact_grip_sequence_available=bool(np.any(np.all(delta[:,:,6]==0,axis=1)))))
    save_csv(root/'component_coverage.csv',rows)
    missing=sum(r['absent_grip'] for r in rows);wrong=sum(r['native_wrong_grip'] for r in rows)
    levels={k:np.mean([r[k] for r in rows]) for k in ('native','packet','any_step','any_coordinate')}
    lines=['# 四个背景候选包含哪些干净动作','',
           f"40 对图像的 320 个规划时点中，背景原生与同状态 clean 策略有 {wrong} 个夹爪开闭分歧。即使允许每个时点独立选择，仍有 {missing} 个时点的四个候选全部与 clean 不同。完整 clean 夹爪序列实际出现在 {sum(r['exact_grip_sequence_available'] for r in rows)}/40 组候选中。",'',
           '| 离线允许的选择 | 到 clean 动作的联合距离 |','|---|---:|']
    for k in levels:lines.append(f'| {k} | {levels[k]:.5f} |')
    lines+=['','packet 只选一套完整原生命令。any_step 允许每步换候选，any_coordinate 允许分别选每步每一维；后二者只用作事后范围参考。全部参照都使用了不可部署的同状态 clean 动作。320 个时点来自 20 个物理状态的两个背景版本，未把时点当成独立 rollout。','',
          '[逐例候选覆盖](component_coverage.csv)']
    (root/'component_coverage.md').write_text('\n'.join(lines)+'\n');print('\n'.join(lines[:9]))
if __name__=='__main__':main(sys.argv[1])
