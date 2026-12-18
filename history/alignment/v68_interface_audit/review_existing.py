"""Deterministic review of existing recordings, not new simulation or evaluation."""
import json
from pathlib import Path
import numpy as np
import av
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .prepare import BASE,SHARED,ASSETS,write


def main():
    ids=['clean_t00_i07','clean_t04_i07','clean_t08_i07']
    lock=BASE/'visual_review_plan.json'
    plan=dict(case_ids=ids,selection='fixed tasks0,4,8 and initialization7; not success-selected',
        models=['warm_baseline','none','current','future'],frames=[0,260,'last'],new_rollouts=0)
    if lock.exists():assert json.loads(lock.read_text())==plan
    else:write(lock,plan)
    target=ASSETS/'existing_video_review';target.mkdir(parents=True,exist_ok=True)
    evidence=[]
    for cid in ids:
        fig,axes=plt.subplots(4,3,figsize=(15,10))
        for row,label in enumerate(plan['models']):
            root=SHARED/'assets/cosmos_visual_alignment'
            folder=root/'v34_action_sensitive_alignment/rollouts/baseline/clean'/cid if label=='warm_baseline' else root/'v67_arps/rollouts'/label/'clean'/cid
            meta=json.loads((folder/'metadata.json').read_text());frames={};last=None;n=0
            with av.open(str(folder/'simulator_rollout.mp4')) as video:
                for i,f in enumerate(video.decode(video=0)):
                    if i in [0,260]:frames[i]=f.to_ndarray(format='rgb24')
                    last=f;n=i+1
            frames['last']=last.to_ndarray(format='rgb24')
            for col,index in enumerate(plan['frames']):
                ax=axes[row,col];frame=frames.get(index,frames['last']);ax.imshow(frame);ax.set_xticks([]);ax.set_yticks([])
                actual=(n-1 if index=='last' or index not in frames else index)
                ax.set_title(f'{label} | frame {actual} | success={meta["success"]}',fontsize=10)
            evidence.append(dict(case_id=cid,model=label,success=meta['success'],video=str(folder/'simulator_rollout.mp4'),frames=n))
        fig.suptitle(cid+' | existing simulator recordings; trajectories diverge after actions',fontsize=13)
        fig.tight_layout();fig.savefig(target/f'{cid}.png',dpi=110);plt.close(fig)
    write(BASE/'visual_review_generated.json',dict(status='completed',images=[str(target/f'{c}.png') for c in ids],sources=evidence,
        selection='tasks0,4,8 independent of outcome',human_review=False))
    print('Three fixed existing-video contact sheets generated; no new rollouts.',flush=True)


if __name__=='__main__':main()
