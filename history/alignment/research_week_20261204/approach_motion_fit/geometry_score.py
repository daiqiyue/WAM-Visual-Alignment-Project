"""Evaluate true moving target coordinates at the exact validation replan windows."""
import sys
import numpy as np
from .fit import HERE,read,sha,save_csv

def main(physics,jobs):
    source=HERE/('geometry_'+physics)
    local=read(HERE.parent/'local_grasp_likelihood/GPU_7549991/clean_readout.json')
    rows=[];total=0;by_split={}
    for task in range(10):
        folder=source/f'task_{task:02d}'
        p=read(folder/'completed.json')
        assert sha(folder/'registered.json')==p['sha256'] and p['source']==sha(HERE/'clean_schedule.json')
        geo={(r['episode'],r['frame']):r for r in read(folder/'registered.json')}
        inputs=HERE/('GPU_'+jobs[task//5])
        feat=inputs/f'task_{task}.json'
        assert sha(feat)==read(inputs/f'receipt_{task}.json')['sha256']
        observed=read(feat)
        assert len(geo)==len(observed)==p['scheduled']
        for r in observed:
            g=geo[r['episode'],r['frame']]
            assert (g['split'],g['block'],g['task'])==(r['split'],r['block'],r['task'])
            np.testing.assert_allclose(100*(np.array(g['hand_xyz'][-1])-np.array(r['state'][:3])),r['delta'],rtol=0,atol=1e-6)
            by_split.setdefault(r['split'],[]).append(g['registered'])
            if r['split']!='validation':continue
            total+=1
            if not g['registered']:continue
            target=np.array(g['actual_xyz'])
            for m in ('memory','dino','dino_shuffled','task_prior'):
                if m=='task_prior':
                    pp=local[str(task)]
                    pos=np.asarray(pp['prior'])@np.asarray(pp['points'])
                else:pos=np.asarray(r['positions'][m])
                err=100*(pos-target)
                rows.append(dict(task=task,episode=r['episode'],frame=r['frame'],block=r['block'],
                     method=m,before_contact=r['before_contact'],error_cm=np.linalg.norm(err),
                     xy_cm=np.linalg.norm(err[:2]),abs_z_cm=abs(err[2])))
    assert total==210
    out=source
    save_csv(out/'validation.csv',rows)
    table=[]
    for b in ['all',0,1,2]:
        for m in ('task_prior','memory','dino','dino_shuffled'):
            part=[r for r in rows if r['method']==m and (b=='all' or r['block']==b)]
            es=sorted({r['episode'] for r in part})
            agg={k:np.mean([np.mean([r[k] for r in part if r['episode']==ep]) for ep in es]) for k in ('error_cm','xy_cm','abs_z_cm')}
            table.append(dict(block=b,method=m,windows=len(part),episodes=len(es),**agg))
    save_csv(out/'summary.csv',table)
    note=['# 三个部署时段的 clean 物体定位','',
       f"原始物理状态注册通过 {sum(by_split['train'])}/{len(by_split['train'])} 个训练窗和 {sum(by_split['validation'])}/210 个验证窗。物体真值逐窗读取，先在同一示范内平均，再 across episodes。".replace('再 across episodes','再对示范等权平均'),
       '', '| 时段 | 当前 DINOv2 | 原生视觉 | 错配 DINOv2 | 任务先验 |','|---|---:|---:|---:|---:|']
    for b in ['all',0,1,2]:
        values={r['method']:r['error_cm'] for r in table if r['block']==b}
        note.append('| '+' | '.join([str(b),*[f'{values[m]:.3f} cm' for m in ('dino','memory','dino_shuffled','task_prior')]])+' |')
    note+=['','三个视觉读出均在同一个固定高度的水平搜索平面内选择物体位置。表中是三维距离误差。 XY 误差和高度误差另列。','',
           '[逐窗数据](validation.csv) · [分块与高度](summary.csv) · [物理注册规则](../geometry_protocol.md)']
    (out/'findings.md').write_text('\n'.join(note)+'\n')
    print('\n'.join(note))

if __name__=='__main__':main(sys.argv[1],sys.argv[2:])
