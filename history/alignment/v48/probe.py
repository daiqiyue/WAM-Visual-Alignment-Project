"""Same-state relative-depth sensitivity only; never generates training targets or policy rollouts."""
from pathlib import Path
import collections
import csv
import hashlib
import json
import os
import time
import numpy as np
import torch
from PIL import Image,ImageDraw
from v33.common import ROOT,SHARED,allocation,digest,now,sha,write
from v34 import safe_storage
from v48.teacher import ASSET,DepthTeacher
BASE=ROOT/'alignment/v48'
OUTPUT=SHARED/'assets/cosmos_visual_alignment/v48_relative_depth_probe/attempt0'


def identity():
    plan=json.loads((BASE/'plan.json').read_text());assert plan['identity_sha256']==digest({k:v for k,v in plan.items() if k!='identity_sha256'})
    for name,expected in plan['sources'].items():assert sha(ROOT/name)==expected,name
    return plan


def main():
    allocation();plan=identity();proof=json.loads((BASE/'preflight_completed.json').read_text())
    assert proof['status']=='completed' and proof['plan_sha256']==plan['identity_sha256']
    assert (ASSET/'model.safetensors').stat().st_size==proof['weights_bytes']
    safe_storage.BASE=BASE;safe_storage.storage_check(300_000_000)
    assert not OUTPUT.exists();OUTPUT.mkdir(parents=True);(OUTPUT/'sequences').mkdir();(OUTPUT/'panels').mkdir()
    (BASE/'results').symlink_to(OUTPUT,target_is_directory=True)
    torch.set_num_threads(4);torch.manual_seed(48);torch.cuda.manual_seed_all(48)
    torch.backends.cudnn.benchmark=False
    started=time.monotonic();teacher=DepthTeacher(proof);write(OUTPUT/'teacher_identity.json',teacher.identity)
    cache={};sequence_evidence={};rows=[];samples=[];encoding_seconds=0.;forward_calls=0;repeat_probe=None
    status=dict(status='running',utc=now(),GPU_job=os.environ['SLURM_JOB_ID'],plan_sha256=plan['identity_sha256'],completed_pairs=0,
        policy_loaded=False,new_training_updates=0,new_policy_rollouts=0)
    write(BASE/'status.json',status)

    def encode(images):
        nonlocal encoding_seconds,forward_calls,repeat_probe
        key=hashlib.sha256(np.stack(images).tobytes()).hexdigest()
        if key not in cache:
            torch.manual_seed(48);torch.cuda.manual_seed_all(48)
            before=time.perf_counter();value=teacher.encode(images);forward_calls+=1
            if repeat_probe is None:
                torch.manual_seed(48);torch.cuda.manual_seed_all(48)
                repeat=teacher.encode(images);forward_calls+=1
                difference=float((repeat['pooled_log_depth']-value['pooled_log_depth']).abs().max())
                repeat_probe=dict(max_abs_pooled_log_depth_difference=difference,same_input_and_seed=True,within_1e5_tolerance=difference<=1e-5,policy_not_loaded=True)
            torch.cuda.synchronize();encoding_seconds+=time.perf_counter()-before
            value.update(input_RGB_sequence_sha256=key,teacher_identity_sha256=digest(teacher.identity),role='exposeddevelopment_depth_diagnosis_only_never_training_target')
            path=OUTPUT/'sequences'/(key+'.pt');assert not path.exists();torch.save(value,path)
            sequence_evidence[key]=dict(path=str(path),sha256=sha(path));cache[key]=value
        return cache[key]

    for item in plan['pairs']:
        path=ROOT/item['npz'];assert sha(path)==item['sha256']
        with np.load(path,allow_pickle=False) as arrays:
            clean_rgb=arrays['clean_rgb'][[0,1]].copy();ood_rgb=arrays['perturbed_rgb'][[0,1]].copy()
        assert clean_rgb.shape==ood_rgb.shape==(2,2,256,256,3)
        clean=[encode([clean_rgb[0,v],clean_rgb[1,v]]) for v in range(2)]
        ood=[encode([ood_rgb[0,v],ood_rgb[1,v]]) for v in range(2)]
        for v,camera in enumerate(['external','wrist']):
            a,b=clean[v]['pooled_log_depth'],ood[v]['pooled_log_depth']
            delta=a[1]-a[0];norm=delta.norm()
            for t,offset in enumerate([0,2]):
                x,y=a[t].flatten().float(),b[t].flatten().float();xc=x-x.mean();yc=y-y.mean()
                assert x.std()>1e-6 and y.std()>1e-6
                r=dict(pair_id=item['pair_id'],task_index=item['task_index'],category=item['category'],camera=camera,RGB_offset=offset,
                    normalized_log_depth_MSE=float((y-x).square().mean()),normalized_log_depth_MAE=float((y-x).abs().mean()),
                    within_depth_map_correlation=float(torch.nn.functional.cosine_similarity(xc[None],yc[None],dim=-1)),
                    relative_log_depth_L2=float((y-x).norm()/x.norm().clamp_min(1e-8)),
                    clean_map_spatial_std=float(x.std()),clean_temporal_change_norm=float(norm),
                    clean_repeat_current_future_MSE=float(delta.square().mean()),motion_metrics_available=bool(norm>1e-8))
                if norm>1e-8:
                    r['OOD_error_over_clean_temporal_change']=float((y-x).norm()/norm)
                    if t==1:r['delta_error_over_clean_temporal_change']=float(((b[1]-b[0])-delta).norm()/norm)
                rows.append(r)
                samples.append(dict(category=item['category'],camera=camera,RGB_offset=offset,task_index=item['task_index'],clean=xc,ood=yc))
        # Everycase gets same visualization, irrespective of its measurements.
        import cv2
        sheet=Image.new('RGB',(1024,4*280+64),'white');draw=ImageDraw.Draw(sheet)
        draw.text((6,4),f"Task{item['task_index']} {item['category']} / {item['pair_id']}",fill='black')
        draw.text((6,24),'Clean RGB/depth; OOD RGB/depth. Relative log depth, common display range per paired camera.',fill='black')
        draw.text((6,44),'Each view is an independent 2-frame sequence. Depth colors are not metric distances.',fill='black')
        for v,camera in enumerate(['external','wrist']):
            fields=[clean[v]['normalized_log_depth'].float(),ood[v]['normalized_log_depth'].float()]
            lo=min(float(z.min()) for z in fields);hi=max(float(z.max()) for z in fields)
            assert hi>lo
            for t,offset in enumerate([0,2]):
                col=v*2+t;x=col*256
                for row,(label,rgb,depth) in enumerate([('clean',clean_rgb[t,v],fields[0][t]),('OOD',ood_rgb[t,v],fields[1][t])]):
                    y=(row*2)*280+64;draw.text((x+4,y+4),f'{label} {camera} RGB+{offset}',fill='black');sheet.paste(Image.fromarray(rgb),(x,y+24))
                    scaled=((depth.numpy()-lo)/(hi-lo)*255).clip(0,255).astype(np.uint8)
                    color=cv2.applyColorMap(scaled,cv2.COLORMAP_VIRIDIS)[:,:,::-1].copy()
                    image=Image.fromarray(color).resize((256,256),Image.Resampling.BILINEAR)
                    y+=280;draw.text((x+4,y+4),f'log-depth range [{lo:.2f},{hi:.2f}]',fill='black');sheet.paste(image,(x,y+24))
        panel=OUTPUT/'panels'/(item['pair_id']+'.png');sheet.save(panel)
        status['completed_pairs']+=1;status['unique_sequences']=len(cache);status['utc']=now();write(BASE/'status.json',status)
        print(json.dumps(dict(pair=item['pair_id'],completed=status['completed_pairs'],unique_sequences=len(cache))),flush=True)
    assert len(rows)==120 and status['completed_pairs']==30
    columns=list(dict.fromkeys(k for row in rows for k in row))
    with (OUTPUT/'measurements.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=columns);writer.writeheader();writer.writerows(rows)
    summaries=[]
    metrics=['normalized_log_depth_MSE','normalized_log_depth_MAE','within_depth_map_correlation','relative_log_depth_L2',
        'clean_map_spatial_std','clean_temporal_change_norm','clean_repeat_current_future_MSE','OOD_error_over_clean_temporal_change','delta_error_over_clean_temporal_change']
    for category in sorted({r['category'] for r in rows}):
        for camera in ['both','external','wrist']:
            selected=[r for r in rows if r['category']==category and (camera=='both' or r['camera']==camera)]
            out=dict(category=category,camera=camera,rows=len(selected),independent_tasks=10)
            for metric in metrics:
                per_task=collections.defaultdict(list)
                for r in selected:
                    if metric in r:per_task[r['task_index']].append(r[metric])
                out[metric]=float(np.mean([np.mean(v) for v in per_task.values()])) if per_task else None
            summaries.append(out)
    discrimination=[]
    for item in samples:
        true=float(torch.nn.functional.cosine_similarity(item['clean'][None],item['ood'][None],dim=-1))
        others=[r for r in samples if all(r[k]==item[k] for k in ['category','camera','RGB_offset']) and r['task_index']!=item['task_index']]
        assert len(others)==9
        wrong=[float(torch.nn.functional.cosine_similarity(r['clean'][None],item['ood'][None],dim=-1)) for r in others]
        discrimination.append(dict(**{k:item[k] for k in ['category','camera','RGB_offset','task_index']},
            correct_pair_correlation=true,mean_wrong_task_correlation=float(np.mean(wrong)),margin=true-float(np.mean(wrong)),correct_beats_all_wrong=bool(true>max(wrong))))
    result=dict(status='completed_teacher_depth_diagnostic',utc=now(),GPU_job=os.environ['SLURM_JOB_ID'],plan_sha256=plan['identity_sha256'],
        teacher_identity=teacher.identity,paired_sources=30,independent_tasks=10,RGB_offsets=[0,2],view_time_rows=120,
        unique_2frame_sequences=len(cache),actual_teacher_forward_calls=forward_calls,new_encoded_RGB_frames=2*forward_calls,first_sequence_repeat=repeat_probe,encoder_seconds=encoding_seconds,
        total_program_seconds=time.monotonic()-started,peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(),
        sequences=sequence_evidence,summaries=summaries,discrimination=discrimination,measurements_sha256=sha(OUTPUT/'measurements.csv'),
        new_training_updates=0,new_policy_rollouts=0,policy_success=None,
        scope='ExistingexposedLongvisualdevelopmentimages only, isolated fromalltrainingcaches. Notnewcontrolbenchmark orrealdepthgroundtruth.',
        interpretation='Depth-onlyanyview excludesmetric/pose/GS, no fullnested/APIequivalenceclaim. Relative-log-depth normalized perjoint2framesequence preserves sharedscale acrossframes. DifferentrepresentationMSEnotrankedagainstTheia. Teacherstabilityandshape/taskretrievaldonotprovepolicybenefit.')
    write(OUTPUT/'summary.json',result);write(BASE/'completed.json',dict(status='completed',utc=now(),GPU_job=os.environ['SLURM_JOB_ID'],summary=str(OUTPUT/'summary.json'),summary_sha256=sha(OUTPUT/'summary.json'),new_training_updates=0,new_policy_rollouts=0))
    status.update(status='completed',utc=now());write(BASE/'status.json',status)
    print(json.dumps(dict(status=result['status'],unique_sequences=len(cache),summaries=summaries),indent=2))

if __name__=='__main__':
    try:main()
    except Exception:
        import traceback
        write(BASE/'failure.json',dict(status='failed_probe_not_policyfailure',utc=now(),error=traceback.format_exc(),GPU_job=os.environ.get('SLURM_JOB_ID'),new_training_updates=0,new_policy_rollouts=0));raise
