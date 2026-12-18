"""Show both directions of the prespecified first-shard discordance, at matched video frames."""
import csv
import hashlib
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

out=Path(__file__).resolve().parent
src=out.parent/'first_teacher_20_ood/cases.csv'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
records=[r for r in csv.DictReader(src.open()) if r['mean_none']!=r['mean_teacher']]
assert {r['case'] for r in records}=={'plus_t01_c1_v0_i07','plus_t01_c1_v0_i08'}
fig,axes=plt.subplots(4,4,figsize=(13,8.3))
sources={}; selected=[]
for j,r in enumerate(records):
    for m,(key,label) in enumerate([('mean_none','Matched baseline'),('mean_teacher','Image teacher')]):
        row=j*2+m
        cap=cv2.VideoCapture(r[key+'_video'])
        n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        assert n==int(r[key+'_steps']) and cap.get(cv2.CAP_PROP_FPS)==20
        frames=[0,100,200,n-1]
        sources[r[key+'_video']]=sha(r[key+'_video'])
        for k,idx in enumerate(frames):
            cap.set(cv2.CAP_PROP_POS_FRAMES,idx)
            ok,bgr=cap.read()
            assert ok and bgr.shape==(192,384,3) and int(cap.get(cv2.CAP_PROP_POS_FRAMES))==idx+1
            ax=axes[row,k];ax.imshow(bgr[:,:,::-1]);ax.set_xticks([]);ax.set_yticks([])
            for spine in ax.spines.values():spine.set_visible(False)
            if row==0:ax.set_title(['Opening','Frame 100','Frame 200','Last recorded frame'][k],fontsize=11)
            if k==0:
                ax.set_ylabel('Start '+str(int(r['case'][-2:]))+'\n'+label,rotation=0,ha='right',va='center',labelpad=6,fontsize=10)
            if k==3:
                result='Success' if int(r[key]) else 'Timeout'
                ax.set_xlabel(f'{result}  ·  {n} steps',fontsize=9,labelpad=2)
        cap.release()
        selected.append(dict(case=r['case'],policy=key,source=r[key+'_video'],frame_indices=frames,outcome=r[key]))
fig.suptitle('One background change, two paired starts',fontsize=17,fontweight='bold',y=.975)
fig.text(.55,.927,'Place both the cream cheese and the butter in the basket. Each frame shows the external and wrist cameras.',ha='center',fontsize=10)
fig.subplots_adjust(top=.87,bottom=.04,left=.14,right=.99,wspace=.03,hspace=.20)
path=out/'paired_rollouts.png'
fig.savefig(path,dpi=145,facecolor='white')
(out/'receipt.json').write_text(json.dumps(dict(selection='All teacher-versus-matched changes in the first 20 verified Plus trials.',source_rows=sha(src),video_sha256=sources,selected=selected,figure_sha256=sha(path)),indent=2))
