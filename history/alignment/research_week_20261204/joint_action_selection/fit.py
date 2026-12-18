"""Fit paired scorers and verify selections after serializing every readout."""
import json
import sys
from pathlib import Path
import numpy as np
from research_week_20261204.causal_approach.gate import read,sha,save_csv
from research_week_20261204.motion_direct.export import encode
from .model import ARMS,inputs,pick,distance

HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'approach_motion_fit'

def load_weights(path):
    with np.load(path,allow_pickle=False) as data:
        return {(t,m):{k:data[f'{t}_{m}_{k}'] for k in ('mean','scale','out','weight')}
                for t in range(10) for m in ARMS}

def main(jobs):
    schedule=read(PREV/'clean_schedule.json')['windows']
    expected={(r['task'],r['episode'],r['frame'],r['block'],r['split']=='train') for r in schedule}
    keys=set();trained=set();valid=set()
    exported={};rows=[];fixtures=[];sources={}
    for t in range(10):
        folder=HERE/('GPU_'+jobs[t//5]);path=folder/f'task_{t}.npz'
        receipt=read(folder/f'receipt_{t}.json');sources[str(path)]=receipt['sha256']
        assert sha(path)==receipt['sha256'] and receipt['protocol']==sha(HERE/'protocol.md') and receipt['model_code']==sha(HERE/'model.py')
        with np.load(path) as d:
            pose,blocks,vision,expert,ids,frames,group,tr=[d[k] for k in ('pose','draws','visual','expert','episode','frame','block','train')]
        assert blocks.shape==(len(ids),4,8,7) and vision.shape==(len(ids),576)
        assert all(np.isfinite(x).all() for x in (pose,blocks,vision,expert))
        assert len(set(zip(ids,frames)))==len(ids)
        keys.update((t,e,f,b,o) for e,f,b,o in zip(ids,frames,group,tr))
        trained.update(ids[tr]);valid.update(ids[~tr])
        center=np.median(blocks,axis=1)
        residual=(expert-center).reshape(len(tr),-1)
        shuffled=vision.copy()
        for b in range(3):
            idx=np.where(tr&(group==b))[0];idx=idx[np.argsort(ids[idx])]
            assert len(set(ids[idx]))==len(idx) and len(idx)>1
            shifted=np.roll(idx,1)
            assert np.all(ids[idx]!=ids[shifted])
            shuffled[idx]=vision[shifted]
        models={}
        for arm in ARMS:
            visual=shuffled if arm=='dino_shuffled' else vision
            x=np.stack([inputs(pose[i],group[i],center[i],None if arm=='state_only' else visual[i]) for i in np.flatnonzero(tr)])
            params={k:np.asarray(v) for k,v in encode(x,residual[tr]).items()}
            models[arm]=params
            for key,v in params.items():exported[f'{t}_{arm}_{key}']=v
        for i in np.flatnonzero(~tr):
            cand=blocks[i];ref=expert[i]
            loss=distance(cand,ref)
            selections=dict(native=0,medoid=int(np.argmin(distance(cand[:,None],cand[None,:]).sum(1))),
                            oracle=int(np.argmin(loss)))
            for arm in ARMS:
                x=inputs(pose[i],group[i],center[i],None if arm=='state_only' else vision[i])
                j,score=pick(models[arm],cand,x)
                selections[arm]=j;fixtures.append((t,arm,cand,x,j,score))
            for arm,j in selections.items():
                diff=np.abs(cand[j]-ref)
                rows.append(dict(task=t,episode=ids[i],frame=frames[i],block=group[i],arm=arm,index=j,joint=loss[j],
                        translation=diff[:,:3].mean(),rotation=diff[:,3:6].mean(),gripper=diff[:,6].mean(),
                        grip_varies=bool(np.any(cand[:,:,6]!=cand[0,:,6])),gripper_changed_from_native=bool(np.any(cand[j,:,6]!=cand[0,:,6]))))
    assert keys==expected and len(keys)==1134 and len(trained)==308 and len(valid)==70 and not trained.intersection(valid)
    out=HERE/'results';out.mkdir();np.savez_compressed(out/'scorers.npz',**exported)
    restored=load_weights(out/'scorers.npz')
    for t,m,cand,x,j,score in fixtures:
        chosen,replay=pick(restored[t,m],cand,x)
        assert j==chosen
        np.testing.assert_array_equal(score,replay)
    save_csv(out/'windows.csv',rows);stats=[]
    for arm in ('native','medoid',*ARMS,'oracle'):
        selected=[r for r in rows if r['arm']==arm]
        assert len(selected)==210
        metrics={k:float(np.mean([np.mean([r[k] for r in selected if r['episode']==ep]) for ep in sorted(valid)]))
                 for k in ('joint','translation','rotation','gripper')}
        stats.append(dict(arm=arm,**metrics,changed=sum(r['index']!=0 for r in selected),
                     grip_changed=sum(r['gripper_changed_from_native'] for r in selected)))
    save_csv(out/'summary.csv',stats)
    (out/'completed.json').write_text(json.dumps(dict(complete=True,weights=sha(out/'scorers.npz'),scored=sha(out/'windows.csv'),
         qualified_by_identity=True,source=sources,clean_train=308,clean_validation=70,fixtures=len(fixtures),summary=stats,
         protocol=sha(HERE/'protocol.md'),model_code=sha(HERE/'model.py'),fit_code=sha(__file__),new_rollouts=0),indent=2))
    lines=['# 完整八步动作块的 clean 开发验证','',
           '308 条训练示范，独立的 70 条开发示范各三个窗口；每条示范等权。分数越低越接近专家，夹爪列是八步中开闭错误的比例。','',
           '| 选择器 | 联合误差 | 平移 | 旋转 | 夹爪 | 换候选 / 210 |','|---|---:|---:|---:|---:|---:|']
    for s in stats:
        lines.append('| {arm} | {joint:.5f} | {translation:.5f} | {rotation:.5f} | {gripper:.5f} | {changed} |'.format(**s))
    lines+=['','oracle 选择使用专家命令，仅作离线参考。开发闭环按预定协议执行。','',
        '[逐窗选择与命令差](windows.csv) · [预设协议](../protocol.md)']
    (out/'findings.md').write_text('\n'.join(lines)+'\n');print('\n'.join(lines))
if __name__=='__main__':main(sys.argv[1:])
