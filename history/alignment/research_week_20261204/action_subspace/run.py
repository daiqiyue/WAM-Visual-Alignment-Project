"""Fit on clean expert action coordinates in a previously learned 3-D command span."""
import json
from pathlib import Path
import numpy as np
from research_week_20261204.approach_motion_fit.fit import ARMS,action,encode,apply_readout,save_csv,read,sha

HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'approach_motion_fit'

def main():
    p=read(PREV/'results/completed.json')
    weights=PREV/'results/clean_motion_weights.json'
    assert sha(weights)==p['checkpoint']
    a=np.array(read(weights)['weights'])
    basis=np.linalg.qr(a.T)[0].T
    np.testing.assert_allclose(basis@basis.T,np.eye(3),atol=1e-12)
    rows=[];xyz=[]
    for t,receipt in enumerate(p['inputs']):
        f=PREV/('GPU_'+receipt['job'])/f'task_{t}.json'
        loc=PREV/'geometry_7551762'/f'task_{t:02d}'
        assert sha(f)==receipt['sha256'] and sha(loc/'registered.json')==read(loc/'completed.json')['sha256']
        physics={(r['episode'],r['frame']):r for r in read(loc/'registered.json')}
        for r in read(f):
            g=physics[r['episode'],r['frame']]
            assert g['registered'] and g['split']==r['split']
            xyz.append(g['actual_xyz']);rows.append(r)
    def col(k):return np.array([r[k] for r in rows])
    state,native,expert,block,ep,task=map(col,('state','native','expert','block','episode','task'))
    tr=col('split')=='train';va=~tr
    assert len(set(ep[tr]))==308 and len(set(ep[va]))==70 and not set(ep[tr]).intersection(ep[va])
    residual=expert-native
    coef=residual@basis.T
    features=np.c_[state,native,np.eye(3)[block]]
    model=dict(scale=[1.]*3,weights=basis.tolist(),tasks={})
    pred={'native':np.zeros_like(residual[va]),'oracle_expert_projection':coef[va]@basis}
    direct={};records=[];stats={};paired=[]
    for arm in (*ARMS,'oracle_position'):
        x=features
        pos=None
        if arm!='state_only':
            pos=np.array(xyz) if arm=='oracle_position' else np.array([r['positions'][arm] for r in rows])
            x=np.c_[features,100*(pos-state[:,:3])]
        full=np.zeros_like(native[va]);limited=np.zeros_like(full)
        for t in range(10):
            train=tr&(task==t);test=va&(task==t)
            ind=task[va]==t
            ptr=encode(x[train],coef[train])
            if arm!='oracle_position':model['tasks'].setdefault(str(t),{})[arm]=ptr
            limited[ind]=apply_readout(ptr,x[test])@basis
            full[ind]=apply_readout(encode(x[train],residual[train]),x[test])
        np.testing.assert_allclose(limited,full@basis.T@basis,atol=1e-12,rtol=0)
        pred[arm]=limited
        direct[arm+'_full12']=full
    for m,correction in {**pred,**direct}.items():
        cmd=np.clip(native[va]+correction,-1,1) if m!='native' else native[va]
        errs=np.abs(cmd-expert[va]).mean(1)
        eps=sorted(set(ep[va]))
        stats[m]=dict(mae=np.mean([errs[ep[va]==e].mean() for e in eps]),third=errs[block[va]==2].mean())
        for j,i in enumerate(np.flatnonzero(va)):
            if m in ARMS:
                chunk=np.zeros((8,7));chunk[:4,:3]=native[i].reshape(4,3)
                emitted,_=action(model,m,task[i],block[i],state[i],chunk,rows[i]['positions'].get(m))
                np.testing.assert_allclose(cmd[j],emitted[:4,:3].flatten(),rtol=0,atol=1e-12)
            records.append(dict(method=m,episode=ep[i],frame=rows[i]['frame'],task=task[i],block=block[i],mae=errs[j]))
    for m in ('native','state_only','dino_shuffled','oracle_position'):
        by={}
        for r in records:
            if r['method'] in ('dino',m):
                by.setdefault((r['task'],r['episode']),{}).setdefault(r['method'],[]).append(r['mae'])
        dif={k:np.mean(v['dino'])-np.mean(v[m]) for k,v in by.items()}
        eq=np.array([np.mean([d for (tasknum,_),d in dif.items() if tasknum==t]) for t in range(10)])
        ci=np.quantile(np.random.default_rng(777).choice(eq,(20000,10)).mean(1),[.025,.975])
        paired.append(dict(ref=m,better=sum(d<0 for d in dif.values()),episodes=len(dif),mean=np.mean(list(dif.values())),
                           task_equal=eq.mean(),lo=ci[0],hi=ci[1]))
    passed=stats['dino']['mae']<min(stats[m]['mae'] for m in ('native','state_only','dino_shuffled')) and (
        stats['dino']['mae']<p['summaries']['dino']['mae'] and stats['dino']['third']<=stats['native']['third'])
    out=HERE/'results';out.mkdir()
    save_csv(out/'windows.csv',records);save_csv(out/'comparisons.csv',paired)
    save_csv(out/'summary.csv',[dict(method=m,**s) for m,s in stats.items()])
    (out/'weights.json').write_text(json.dumps(model))
    (out/'completed.json').write_text(json.dumps(dict(qualified=bool(passed),stats=stats,weights=sha(out/'weights.json'),
                              prior=sha(weights),protocol=sha(HERE/'protocol.md'),new_rollouts=0),indent=2))
    notes=['# 直接用命令误差监督视觉读出','','308 条 clean 训练示范，70 条独立开发示范。各项 MAE 均取前三个干预块中每块头四步的平移。','',
           '| 输入 | 三维动作子空间 MAE | 第三块 | 完整十二维读出 MAE |','|---|---:|---:|---:|']
    for m in ('native','state_only','memory','dino','dino_shuffled','oracle_position','oracle_expert_projection'):
        s=stats[m];full=stats.get(m+'_full12',{}).get('mae')
        notes.append(f"| {m} | {s['mae']:.6f} | {s['third']:.6f} | "+(f'{full:.6f}' if full is not None else '—')+' |')
    notes+=['','oracle_position 使用真实当前物体中心；oracle_expert_projection 使用真实专家命令，均为离线参考。','',
            ('通过晋级标准。' if passed else '未通过晋级标准，停止本分支的闭环扩展。'),'',
            '[逐示范配对汇总](comparisons.csv) · [逐窗口](windows.csv) · [锁定条件](../protocol.md)']
    (out/'findings.md').write_text('\n'.join(notes)+'\n');print('\n'.join(notes))
if __name__=='__main__':main()
