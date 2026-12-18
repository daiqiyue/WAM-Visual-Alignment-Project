"""Existing teacher motion-location maps: clean quality and read-only OOD diagnosis."""
from pathlib import Path
import collections
import csv
import hashlib
import io
import json
import os
import math
import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoImageProcessor
os.environ.setdefault('MPLCONFIGDIR','/tmp/researcher_v53_motionmaps')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from v33.common import ROOT,SHARED,digest,now,sha,write
from v34 import safe_storage
from v6.data import Windows

BASE=Path(__file__).resolve().parent
OUTPUT=SHARED/'assets/cosmos_visual_alignment/v53_policy_attention/target_diagnostic_attempt0'


def probability(a,b):
    change=(b.float()-a.float()).reshape(196,-1).norm(dim=-1)
    if float(change.sum())<=1e-8:return None
    return (change+1e-12)/(change.sum()+196e-12)


def descriptors(p):
    if p is None:return dict(entropy=None,top20_mass=None,contrast_std=None)
    return dict(entropy=float(-(p*p.log()).sum()/math.log(196)),
        top20_mass=float(p.topk(20).values.sum()),contrast_std=float((196*p).std()))


def main():
    torch.set_num_threads(2);assert not torch.cuda.is_initialized()
    plan=json.loads((BASE/'plan.json').read_text())
    assert plan['identity_sha256']==digest({k:v for k,v in plan.items() if k!='identity_sha256'})
    for name,expected in plan['sources'].items():assert sha(ROOT/name)==expected,name
    safe_storage.BASE=BASE;capacity=safe_storage.storage_check(25_000_000)
    OUTPUT.mkdir(parents=True,exist_ok=False);(BASE/'results').symlink_to(OUTPUT,target_is_directory=True)
    processor=AutoImageProcessor.from_pretrained(str(ROOT/'alignment/v6/assets/theia_backbone'),local_files_only=True)
    cache=ROOT/'alignment/v6/cache/theia/c91c89f743135cbc';identity=json.loads((cache/'identity.json').read_text())
    teacher_hash=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest();assert cache.name==teacher_hash[:16]
    data=Windows('train');train_ids={e['episode_index'] for e in data.episodes};assert len(train_ids)==308
    train_rows=[];train_sources={};image_sets=[]
    for index in plan['training_indices']:
        spec=data.spec(index);assert spec['episode_index'] in train_ids and spec['split']=='train'
        _,frames=data.episode(spec['episode_index']);t=spec['frame'];views=[]
        for view,camera in enumerate(['image','wrist_image']):
            assert t+2<len(frames[camera]);images=[frames[camera][t],frames[camera][t+2]];values=[]
            for frame,image in zip([t,t+2],images):
                p=cache/f"train_e{spec['episode_index']}_f{frame}_v{view}.pt";raw=p.read_bytes()
                value=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=False)
                assert value['teacher_identity']==teacher_hash and value['rgb_sha256']==hashlib.sha256(image.tobytes()).hexdigest()
                assert value['feature'].shape==(14,14,768);values.append(value['feature'].float());train_sources[str(p)]=hashlib.sha256(raw).hexdigest()
            motion=probability(*values);stats=descriptors(motion)
            pixels=processor(images=images,return_tensors='pt')['pixel_values'];assert pixels.shape==(2,3,224,224)
            rgb_score=(pixels[1]-pixels[0]).square().mean(0).reshape(14,16,14,16).mean(dim=(1,3)).flatten()
            rgb_prob=(rgb_score+1e-12)/(rgb_score.sum()+196e-12) if float(rgb_score.sum())>1e-8 else None
            train_rows.append(dict(index=index,episode_index=spec['episode_index'],task_index=spec['task_index'],frame=t,
                camera=['external','wrist'][view],valid_motion=motion is not None,**stats,
                cosine_with_RGB_motion=float(F.cosine_similarity(motion,rgb_prob,dim=0)) if motion is not None and rgb_prob is not None else None))
            mean=pixels.new_tensor(processor.image_mean)[None,:,None,None];std=pixels.new_tensor(processor.image_std)[None,:,None,None]
            rgb=(pixels*std+mean).clamp(0,1).permute(0,2,3,1).numpy()
            views.append(dict(rgb=rgb,motion=motion,rgb_prob=rgb_prob))
        image_sets.append((index,spec,views))
    assert len(train_rows)==40 and len({r['task_index'] for r in train_rows})==10
    # These images contain clean training data only; retain every selected case.
    for task in range(10):
        selected=[x for x in image_sets if x[1]['task_index']==task];assert len(selected)==2
        fig,axes=plt.subplots(4,4,figsize=(10,10),layout='constrained')
        for block,(index,spec,views) in enumerate(selected):
            for view,content in enumerate(views):
                ax=axes[2*block+view];ax[0].imshow(content['rgb'][0]);ax[1].imshow(content['rgb'][1])
                for column,key in [(2,'motion'),(3,'rgb_prob')]:
                    ax[column].imshow(content['rgb'][0])
                    if content[key] is not None:ax[column].imshow((196*content[key]).reshape(14,14),cmap='magma',alpha=.6,extent=(0,223,223,0),vmin=0,vmax=3)
                ax[0].set_ylabel(f"e{spec['episode_index']}:f{spec['frame']}\n"+['external','wrist'][view],fontsize=8)
                for item in ax:item.set_xticks([]);item.set_yticks([])
        for ax,title in zip(axes[0],['Current clean RGB','Clean RGB +2','Theia change-location','RGB change-location']):ax.set_title(title,fontsize=9)
        fig.suptitle(f'Fixed clean training task {task} · diagnostic maps, not GT object masks\nShared color scale0–3×uniform; no metric clipping',fontsize=10)
        fig.savefig(OUTPUT/f'training_task{task}.png',dpi=120);plt.close(fig)
    # No fit or training targets below: existing evaluation-only feature files.
    comparison=json.loads((ROOT/'alignment/v49/probe_results/teacher_comparison.json').read_text())
    original={name:json.loads((ROOT/path).read_text()) for name,path in plan['evaluation_teacher_records'].items()}
    features={};eval_sources={}
    def feature(name,key):
        if (name,key) not in features:
            source=original[name];path=Path(source['measurements']).parent/'features'/(key+'.pt');raw=path.read_bytes()
            value=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=False);hashed=hashlib.sha256(raw).hexdigest()
            assert hashed==comparison['feature_sources_sha256'][str(path)]
            assert value['RGB_sha256']==key and value['teacher_identity']==source['teacher_identity'] and value['role']=='evaluation only, never a training target cache'
            f=value['feature'].float();assert f.shape==(196,768) and torch.isfinite(f).all()
            features[name,key]=f;eval_sources[str(path)]=hashed
        return features[name,key]
    eval_rows=[]
    for pair in plan['pairs']:
        path=ROOT/pair['npz'];assert sha(path)==pair['sha256']
        with np.load(path,allow_pickle=False) as arrays:
            for a,b in [('clean_states','perturbed_states'),('proprio','perturbed_proprio'),('camera_geometry','perturbed_camera_geometry')]:assert np.array_equal(arrays[a],arrays[b])
            images=[arrays['clean_rgb'],arrays['perturbed_rgb']];assert all(a.shape==(5,2,256,256,3) for a in images)
            keys=[[[hashlib.sha256(np.ascontiguousarray(image[t,v]).tobytes()).hexdigest() for v in range(2)] for t in range(5)] for image in images]
            for name in ['Theia','DINOv3']:
                for t in range(4):
                    for view,camera in enumerate(['external','wrist']):
                        maps=[probability(feature(name,group[t][view]),feature(name,group[t+1][view])) for group in keys]
                        a,b=maps;valid=a is not None and b is not None
                        row=dict(teacher=name,pair_id=pair['pair_id'],task_index=pair['task_index'],category=pair['category'],camera=camera,
                            RGB_from=2*t,RGB_to=2*t+2,valid_pair=valid,clean_valid=a is not None,OOD_valid=b is not None,
                            clean_entropy=descriptors(a)['entropy'],OOD_entropy=descriptors(b)['entropy'],
                            clean_top20_mass=descriptors(a)['top20_mass'],OOD_top20_mass=descriptors(b)['top20_mass'],
                            RGB_unchanged=bool(all(np.array_equal(images[0][u,view],images[1][u,view]) for u in [t,t+1])),
                            JS_bits=None,total_variation=None,centered_map_cosine=None,top20_overlap=None)
                        if valid:
                            middle=.5*(a+b);js=.5*((a*(a/middle).log()).sum()+(b*(b/middle).log()).sum())/math.log(2)
                            da,db=a-1/196,b-1/196
                            row.update(JS_bits=max(0.,float(js)),total_variation=float(.5*(a-b).abs().sum()),
                                centered_map_cosine=float(F.cosine_similarity(da,db,dim=0)) if min(float(da.norm()),float(db.norm()))>1e-8 else None,
                                top20_overlap=len(set(a.topk(20).indices.tolist())&set(b.topk(20).indices.tolist()))/20)
                        eval_rows.append(row)
    assert len(eval_rows)==480
    summaries=[]
    for name in ['Theia','DINOv3']:
        for category in ['Light Conditions','Background Textures','Sensor Noise']:
            for camera in ['external','wrist']:
                selected=[r for r in eval_rows if r['teacher']==name and r['category']==category and r['camera']==camera]
                row=dict(teacher=name,category=category,camera=camera,correlated_intervals=40,independent_tasks=10,
                    valid_intervals=sum(r['valid_pair'] for r in selected),unchanged_RGB_intervals=sum(r['RGB_unchanged'] for r in selected))
                for metric in ['JS_bits','total_variation','centered_map_cosine','top20_overlap','clean_entropy','OOD_entropy','clean_top20_mass','OOD_top20_mass']:
                    grouped=collections.defaultdict(list)
                    for r in selected:
                        if r[metric] is not None:grouped[r['task_index']].append(r[metric])
                    row[metric]=float(np.mean([np.mean(values) for values in grouped.values()])) if grouped else None
                summaries.append(row)
    for name,rows in [('clean_training_maps',train_rows),('existing_pair_maps',eval_rows)]:
        with (OUTPUT/(name+'.csv')).open('w') as stream:
            w=csv.DictWriter(stream,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    assert not torch.cuda.is_initialized()
    write(OUTPUT/'summary.json',dict(status='completed_CPU_target_maps_not_policy_training',utc=now(),CPU_job=os.environ['SLURM_JOB_ID'],
        plan_sha256=plan['identity_sha256'],training_rows=train_rows,OOD_diagnostic=summaries,
        clean_source_hashes=train_sources,eval_source_hashes=eval_sources,storage_actual=capacity,
        no_teacher_model_loaded=True,no_new_teacher_encoding=True,new_policy_updates=0,new_rollouts=0,
        policy_training_admitted=False,limitations='Fixed Theia candidate, DINOcontextonly. Fortyintervals/group correlatewithin10tasks. LowJS may reflect nearlyuniform maps; entropy/top20/contrast retained. Not groundtruth object masks or controlbenefit. SensorwristRGBunchanged. OODfeaturesnevertrainingtargets.'))
    write(BASE/'completed.json',dict(status='completed',utc=now(),CPU_job=os.environ['SLURM_JOB_ID'],summary_sha256=sha(OUTPUT/'summary.json'),all20clean_visual_cases_review='pending',policy_training_admitted=False))
    print(json.dumps(dict(status='completed',OOD_diagnostic=summaries),indent=2))


if __name__=='__main__':
    try:main()
    except Exception:
        import traceback
        write(BASE/'failure.json',dict(status='failed_CPU_target_maps_no_policy_impact',utc=now(),error=traceback.format_exc()))
        raise
