"""Measure whether temporal supervision of the four executed translations matters."""
import json
import sys
from pathlib import Path
import numpy as np
from research_week_20261204.approach_motion_fit.fit import apply_readout,action,ARMS,encode,ridge,read,save_csv,sha

HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'approach_motion_fit'
TARGETS=('end8','end4','path4')


def forecast_error(v,truth,target):
    res=(v-truth).reshape(len(v),-1,3)
    if target=='path4':
        res=np.cumsum(res,axis=1)
    distance=np.linalg.norm(res,axis=2)
    return distance.mean(1),distance[:,-1]


def main(labeljob,jobs):
    p=read(PREV/'results/completed.json')
    observations=[];tracks=[]
    for t,receipt in enumerate(p['inputs']):
        src=PREV/('GPU_'+jobs[t//5])/f'task_{t}.json'
        directory=PREV/('geometry_'+labeljob)/f'task_{t:02d}'
        gf=directory/'registered.json'
        assert sha(src)==receipt['sha256'] and sha(gf)==read(directory/'completed.json')['sha256']
        labels={(r['episode'],r['frame']):r for r in read(gf)}
        for r in read(src):
            g=labels[r['episode'],r['frame']]
            assert (g['split'],g['block'],g['task'])==(r['split'],r['block'],r['task'])
            path=np.array(g['hand_xyz'])
            assert path.shape==(9,3)
            np.testing.assert_allclose(100*(path[-1]-r['state'][:3]),r['delta'],atol=1e-6,rtol=0)
            observations.append(r);tracks.append(path)
    def col(key):return np.array([r[key] for r in observations])
    paths=np.asarray(tracks)
    state,native,expert=map(col,('state','native','expert'))
    fold,task,ep,block=map(col,('fold','task','episode','block'))
    tr=col('split')=='train';va=~tr
    assert (tr.sum(),va.sum(),len(set(ep[tr])),len(set(ep[va])))==(924,210,308,70)
    assert not set(ep[tr]).intersection(ep[va])
    # Storage precision matches the current policy observation at the first sample.
    paths[:,0]=state[:,:3]
    deltas=dict(end8=col('delta'),end4=100*(paths[:,4]-paths[:,0]),
                path4=(100*np.diff(paths[:,:5],axis=1)).reshape(len(paths),12))
    np.testing.assert_allclose(deltas['end4'],deltas['path4'].reshape(-1,4,3).sum(1),atol=1e-12)
    base=np.c_[state,native,np.eye(3)[block]]
    expert_x=np.c_[state,expert,np.eye(3)[block]]
    out=HERE/'results';out.mkdir()
    allrows=[];summary=[];groups={};models={}
    for target in TARGETS:
        motion=deltas[target]
        nominal=np.full_like(motion,np.nan)
        for test in [*(fold==k for k in range(5)),va]:
            train=tr&~test
            assert not set(ep[train]).intersection(ep[test])
            nominal[test]=ridge(expert_x[train],motion[train],base[test])
        residual=motion-nominal
        assert np.isfinite(residual).all()
        scale=np.maximum(np.sqrt(np.mean(residual[tr]**2,axis=0)),.04)
        z=residual[tr]/scale
        matrix=np.linalg.solve(z.T@z+tr.sum()*.7*np.eye(z.shape[1]),z.T@(expert-native)[tr])
        model=dict(scale=scale.tolist(),weights=matrix.tolist(),tasks={})
        estimated=dict(native=np.zeros_like(residual[va]),true_hand=residual[va])
        for arm in ARMS:
            features=base
            if arm!='state_only':
                pos=np.array([r['positions'][arm] for r in observations])
                features=np.c_[base,100*(pos-state[:,:3])]
            pred=np.full_like(residual[va],np.nan)
            for t in range(10):
                train=tr&(task==t); test=va&(task==t)
                coef=encode(features[train],residual[train])
                model['tasks'].setdefault(str(t),{})[arm]=coef
                pred[task[va]==t]=apply_readout(coef,features[test])
            estimated[arm]=pred
        models[target]=model
        stats=groups[target]={}
        for arm,v in estimated.items():
            raw=native[va]+(v/scale)@matrix
            act=native[va] if arm=='native' else np.clip(raw,-1,1)
            err=np.abs(act-expert[va]).mean(1)
            trajectory,end=forecast_error(nominal[va]+v,motion[va],target)
            for j,i in enumerate(np.flatnonzero(va)):
                if arm in ARMS:
                    chunk=np.zeros((8,7));chunk[:4,:3]=native[i].reshape(4,3)
                    a,_=action(model,arm,task[i],block[i],state[i],chunk,observations[i]['positions'].get(arm))
                    np.testing.assert_allclose(a[:4,:3].ravel(),act[j],atol=1e-12,rtol=0)
                allrows.append(dict(target=target,arm=arm,episode=ep[i],task=task[i],frame=observations[i]['frame'],
                                    block=block[i],mae=err[j],mean_position_cm=trajectory[j],endpoint_cm=end[j]))
            def average(values):
                return np.mean([values[ep[va]==e].mean() for e in sorted(set(ep[va]))])
            stats[arm]=dict(mae=average(err),motion=average(trajectory),endpoint=average(end),third=err[block[va]==2].mean())
            summary.append(dict(target=target,arm=arm,**stats[arm]))
            if target=='end8':
                prev=p['summaries']['true_hand8' if arm=='true_hand' else arm]
                np.testing.assert_allclose([stats[arm]['mae'],stats[arm]['motion']],[prev['mae'],prev['hand_cm']],rtol=0,atol=1e-10)
    q=groups['path4']
    checks=dict(action=q['dino']['mae']<min(q[k]['mae'] for k in ('native','state_only','dino_shuffled')),
                vs_eight=q['dino']['mae']<groups['end8']['dino']['mae'],
                motion=q['dino']['motion']<min(q[k]['motion'] for k in ('state_only','dino_shuffled')),
                third=q['dino']['third']<=q['native']['third'])
    save_csv(out/'windows.csv',allrows);save_csv(out/'summary.csv',summary)
    for key in ('end4','path4'):
        (out/(key+'_weights.json')).write_text(json.dumps(models[key]))
    passed=all(checks.values())
    (out/'completed.json').write_text(json.dumps(dict(qualified=bool(passed),checks={k:bool(v) for k,v in checks.items()},
                   summaries=groups,protocol=sha(HERE/'protocol.md'),weights=sha(out/'path4_weights.json'),
                   n_train=int(tr.sum()),n_val=int(va.sum()),windows=sha(out/'windows.csv'),new_rollouts=0),indent=2))
    lines=['# 匹配实际执行时间的轨迹监督','',
           '308 条 clean 训练示范，70 条验证示范，原八步目标与此前 6 组的动作和运动误差均在 1e-10 内复现。','',
           '| 运动目标 | 原生 MAE | 本体 | DINOv2 | 错配 | 真实未来（离线） | DINOv2 第三块 |','|---|---:|---:|---:|---:|---:|---:|']
    for target in TARGETS:
        s=groups[target]
        lines.append('| '+' | '.join([target,*[f"{s[m]['mae']:.6f}" for m in ('native','state_only','dino','dino_shuffled','true_hand')],f"{s['dino']['third']:.6f}"])+' |')
    lines+=['','三维终点分别为 8 步、4 步，path4 为 4 个连续单步的三维位移。主要候选为 path4。其预测的四个手位置的平均距离误差为 DINOv2 %.3f cm、本体 %.3f cm、错配 %.3f cm。'%(q['dino']['motion'],q['state_only']['motion'],q['dino_shuffled']['motion']),'',
          ('通过预定条件，进入直接开发评测。' if passed else '未通过预定条件，此组不进入闭环。'),'',
          '[全部分支和位移误差](summary.csv) · [逐窗口](windows.csv) · [预设条件](../protocol.md)']
    (out/'findings.md').write_text('\n'.join(lines)+'\n');print('\n'.join(lines))
if __name__=='__main__':main(sys.argv[1],sys.argv[2:])
