"""Separate shifted candidate generation from selection at identical physical states."""
import sys
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
import torch
from PIL import Image
from wrappers.models import CurrentObservation
from v321_grasp_background_transfer import transfer
from v499_authorized_ice_evaluation.dispatch import live_allocation
from research_week_20261204.local_grasp_likelihood.run import Extractor
from .extract import HERE,ALIGN,proposals,appearance,read,sha
from .fit import load_weights,save_csv
from .model import ARMS,inputs,pick,distance

@torch.no_grad()
def collect(suite):
    job=live_allocation()['JobId'];out=HERE/('GPU_'+job);out.mkdir(exist_ok=True)
    b=ALIGN/'v321_grasp_background_transfer'
    prev=read(b/('GPU_7231774' if suite=='clean' else 'GPU_7231775')/'completed.json')['rows']
    frozen=read(b/'plan.json')
    original=transfer.render_and_score.inputs(transfer.SNAPSHOT_JOB)
    _,fixed,proto,_=original
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    packets=[];features=[];poses=[];items=[]
    with TemporaryDirectory() as temp:
        with patch.object(transfer.render_and_score,'BASE',HERE),patch.object(transfer.render_and_score,'inputs',lambda _:original):
            transfer.render_and_score.render(transfer.SNAPSHOT_JOB,suite,temp)
        ext=Extractor(Path(temp)/'runtime')
        for cid,r in prev.items():
            parent=r['clean'];stamp=read(out/suite/(cid+'.json'))['frames']['16']
            assert stamp==r['stamp'] and stamp['archived_state_max_abs']==0
            with np.load(Path(temp)/(cid+'.npz')) as a:
                transfer.registered_score.check_arrays(a,16,stamp)
                imgs=[a['16_'+v] for v in ('image','wrist')];pose=a['16_pose']
            name=proto['cases'][cid]['actual']['instruction']
            obs=CurrentObservation(*imgs,pose,name)
            seed=7+stamp['frame']//8
            ext.rt.reference_cache.clear()
            raw,values=proposals(ext.rt,obs,seed)
            np.testing.assert_array_equal(raw[0],ext.rt.predict_action(obs,seed))
            small=[np.asarray(Image.fromarray(v).resize((128,128),Image.Resampling.BOX)) for v in imgs]
            vis=appearance(ext,CurrentObservation(*small,pose,name))
            items.append(dict(case=cid,parent=parent,task=int(frozen['task_map'][str(fixed['episodes'][parent]['task'])]),
                    physics=stamp['exact_physics_hash'],pose=stamp['proprio'],seed=seed,frame=stamp['frame']))
            packets.append(values);features.append(vis);poses.append(pose)
        ext.verify()
    file=out/(suite+'_measurements.npz')
    np.savez_compressed(file,draws=packets,visual=features,pose=poses)
    (out/(suite+'_receipt.json')).write_text(json.dumps(dict(items=items,sha256=sha(file),protocol=sha(HERE/'background_protocol.md'))))
    print('verified snapshot packets',suite,len(items),flush=True)

def score(job):
    out=HERE/('GPU_'+job);bodies={}
    for suite in ('clean','plus'):
        receipt=read(out/(suite+'_receipt.json'));f=out/(suite+'_measurements.npz')
        assert sha(f)==receipt['sha256'] and receipt['protocol']==sha(HERE/'background_protocol.md')
        with np.load(f) as a:
            bodies[suite]={r['case']:(r,a['draws'][i],a['visual'][i],a['pose'][i]) for i,r in enumerate(receipt['items'])}
    assert len(bodies['clean'])==20 and len(bodies['plus'])==40
    weights=load_weights(HERE/'results/scorers.npz')
    data=[]
    for cid,(o,draw,v,pose) in bodies['plus'].items():
        c,clean,cv,cp=bodies['clean'][o['parent']]
        assert all(o[k]==c[k] for k in ('physics','pose','task','seed','frame'))
        np.testing.assert_array_equal(cp,pose);target=clean[0]
        chosen={'native':0,'oracle':int(np.argmin(distance(draw,target)))}
        for arm in (*ARMS,'privileged_clean_image'):
            label='dino' if arm=='privileged_clean_image' else arm
            img=None if label=='state_only' else (cv if arm=='privileged_clean_image' else v)
            x=inputs(pose,1,np.median(draw,axis=0),img)
            chosen[arm]=pick(weights[o['task'],label],draw,x)[0]
        for arm,idx in chosen.items():
            delta=np.abs(draw[idx]-target)
            data.append(dict(case=cid,physical_parent=o['parent'],task=o['task'],arm=arm,index=idx,
                distance=distance(draw[idx],target),translation=delta[:,:3].mean(),rotation=delta[:,3:6].mean(),
                gripper=delta[:,6].mean(),mean_clean_draw_spread=distance(clean[1:],target).mean(),
                mean_ood_draw_spread=distance(draw[1:],draw[0]).mean()))
    save_csv(out/'background_cases.csv',data)
    summary=[]
    for m in ('native','state_only','dino','dino_shuffled','privileged_clean_image','oracle'):
        rows=[r for r in data if r['arm']==m];n=[r for r in data if r['arm']=='native']
        by={r['case']:r['distance'] for r in n};ds=np.array([r['distance']-by[r['case']] for r in rows])
        tmeans=np.array([np.mean([e for e,r in zip(ds,rows) if r['task']==t]) for t in range(10)])
        ci=np.quantile(np.random.default_rng(777).choice(tmeans,(20000,10)).mean(1),[.025,.975])
        summary.append(dict(arm=m,n=len(rows),**{k:np.mean([r[k] for r in rows]) for k in ('distance','translation','rotation','gripper')},
                improved=sum(ds<0),task_diff=tmeans.mean(),low=ci[0],high=ci[1]))
    save_csv(out/'background_summary.csv',summary)
    base=summary[0]['distance'];best=summary[-1]['distance']
    lines=['# 相同物理状态下的背景扰动与联合动作候选','',
           '40 对图像来自 20 个抓取前物理状态，每个状态两个背景版本。物理状态和本体哈希均相同。距离以同状态原生 clean 动作为参考，越小越接近。','',
           '| 选择方式 | 联合距离 | 平移 | 旋转 | 夹爪 |','|---|---:|---:|---:|---:|']
    for s in summary:
        lines.append('| {arm} | {distance:.5f} | {translation:.5f} | {rotation:.5f} | {gripper:.5f} |'.format(**s))
    lines+=['',f'逐例预知 clean 动作并在四个背景候选中作最佳选择，可消去相对原生的平均偏差比例为 {100*(base-best)/base:.1f}%。仅重新采样 clean 动作的平均距离为 {np.mean([r["mean_clean_draw_spread"] for r in data]):.5f}。参照动作本身来自冻结策略，不能换算为成功率。','',
            '[逐案例](background_cases.csv) · [配对差及按任务重采样区间](background_summary.csv)']
    (out/'findings.md').write_text('\n'.join(lines)+'\n');print('\n'.join(lines))
if __name__=='__main__':
    if sys.argv[1]=='score':score(sys.argv[2])
    else:collect(sys.argv[1])
