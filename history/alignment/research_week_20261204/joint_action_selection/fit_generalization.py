"""Inspect the already fitted clean scorers without changing or selecting weights."""
import numpy as np
from .fit import HERE,read,sha,save_csv,load_weights
from .model import ARMS,inputs,distance

def main():
    out=HERE/'results';p=read(out/'completed.json')
    assert p['weights']==sha(out/'scorers.npz')
    fitted=load_weights(out/'scorers.npz');rows=[];params=[]
    for path,h in p['source'].items():
        t=int(path.rsplit('task_',1)[1].split('.')[0]);assert sha(path)==h
        with np.load(path) as a:
            tr=a['train'];eyes=a['visual'];ep=a['episode'];block=a['block']
            center=np.median(a['draws'],axis=1);expert=a['expert']
            for m in ARMS:
                vision=eyes.copy()
                if m=='dino_shuffled':
                    for b in range(3):
                        idx=np.where(tr&(block==b))[0];idx=idx[np.argsort(ep[idx])]
                        vision[idx]=eyes[np.roll(idx,1)]
                x=np.stack([inputs(a['pose'][i],block[i],center[i],None if m=='state_only' else vision[i]) for i in range(len(tr))])
                q=fitted[t,m]
                np.testing.assert_allclose(x[tr].mean(0),q['mean'],atol=1e-12,rtol=0)
                z=(x-q['mean'])/q['scale']
                eigen=np.maximum(np.linalg.eigvalsh(z[tr]@z[tr].T),0)
                dof=1+np.sum(eigen/(eigen+tr.sum()*.7))
                params.append(dict(task=t,arm=m,predictors=x.shape[1],train_windows=int(tr.sum()),effective_parameters_per_output=dof))
                pred=(q['out']+z@q['weight']).reshape(-1,8,7)+center
                pred[:,:,6]=np.clip(pred[:,:,6],0,1)
                score=distance(pred,expert)
                selected=np.abs(a['draws']-pred[:,None])
                j=np.argmin((selected[...,:3].mean((2,3))+selected[...,3:6].mean((2,3))+selected[...,6].mean(2))/3,axis=1)
                chosen=distance(a['draws'][np.arange(len(tr)),j],expert)
                for split,use in [('train',tr),('validation',~tr)]:
                    for e in sorted(set(ep[use])):
                        group=use&(ep==e)
                        rows.append(dict(task=t,episode=e,arm=m,split=split,predicted_joint_error=score[group].mean(),selected_joint_error=chosen[group].mean()))
    save_csv(out/'fit_effective_parameters.csv',params);save_csv(out/'fit_episode_errors.csv',rows)
    lines=['# 选择前的联合命令预测','',
       '固定三组已训练权重，复算 308 条训练与 70 条验证示范。预测列计分未经候选约束的读出；实际执行的策略只能选完整候选。有效参数数使用每任务标准化岭回归帽子矩阵的迹，包含截距。','',
       '| 分支 | 每输出平均有效参数数 | 训练联合预测误差 | 验证联合预测误差 | 验证所选候选误差 |','|---|---:|---:|---:|---:|']
    for m in ARMS:
        dof=np.mean([r['effective_parameters_per_output'] for r in params if r['arm']==m])
        def mean(split,key):return np.mean([r[key] for r in rows if r['arm']==m and r['split']==split])
        val=mean('validation','selected_joint_error')
        old=next(s for s in p['summary'] if s['arm']==m)['joint']
        np.testing.assert_allclose(val,old,rtol=0,atol=1e-12)
        lines.append(f"| {m} | {dof:.1f} | {mean('train','predicted_joint_error'):.5f} | {mean('validation','predicted_joint_error'):.5f} | {val:.5f} |")
    lines+=['','[各任务维度和有效参数数](fit_effective_parameters.csv) · [各示范预测误差](fit_episode_errors.csv)']
    (out/'fit_generalization.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines[-6:]))
if __name__=='__main__':main()
