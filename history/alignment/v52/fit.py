"""Fit a fixed teacher channel basis using clean training-cache pairs only."""
from pathlib import Path
import collections
import hashlib
import io
import json
import os
import re
import time
import torch
from v33.common import ROOT,SHARED,digest,now,sha,write
from v34 import safe_storage

BASE=Path(__file__).resolve().parent
OUTPUT=SHARED/'assets/cosmos_visual_alignment/v52_clean_motion_subspace/fit_attempt0'


def main():
    started=time.perf_counter();torch.set_num_threads(2)
    plan=json.loads((BASE/'fit_plan.json').read_text())
    assert plan['identity_sha256']==digest({k:v for k,v in plan.items() if k!='identity_sha256'})
    for name,expected in plan['sources'].items():assert sha(ROOT/name)==expected,name
    manifest=json.loads((ROOT/'dataset_split_v3.json').read_text())
    episodes=sorted((e for e in manifest['episodes'] if e['split']=='train' and e['length']>=9),key=lambda e:e['episode_index'])
    validation={e['episode_index'] for e in manifest['episodes'] if e['split']=='validation' and e['length']>=9}
    assert len(episodes)==308 and len(validation)==71
    train_ids={e['episode_index'] for e in episodes};assert not train_ids&validation
    cache=ROOT/plan['training_cache'];identity=json.loads((cache/'identity.json').read_text())
    teacher_id=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    assert cache.name==teacher_id[:16] and identity['dataset_split']==manifest['identity_sha256']
    # Capture names first. Subsequent new cache entries from running jobs cannot
    # change this fit selection. Only train-prefixed names can enter the index.
    listed_at=now();index=collections.defaultdict(set);pattern=re.compile(r'train_e(\d+)_f(\d+)_v([01])\.pt')
    for path in cache.iterdir():
        m=pattern.fullmatch(path.name)
        if m and int(m[1]) in train_ids:index[(int(m[1]),int(m[2]))].add(int(m[3]))
    selection=[]
    for episode in episodes:
        ep=episode['episode_index'];length=episode['length']
        available=[f for (e,f),views in index.items() if e==ep and f+2<length and views=={0,1} and index.get((e,f+2))=={0,1}]
        assert len(available)>=2,dict(episode=ep,available_valid_cached_frames=len(available))
        chosen=[]
        for fraction in [.25,.75]:
            anchor=int((length-1)*fraction)
            frame=min((f for f in available if f not in chosen),key=lambda f:(abs(f-anchor),f));chosen.append(frame)
            selection.append(dict(episode_index=ep,task_index=episode['task_index'],frame=frame,
                anchor_fraction=fraction,anchor_frame=anchor,split='train',future_frame=frame+2))
    assert len(selection)==616 and len({s['episode_index'] for s in selection})==308
    assert not (BASE/'fit_selection.json').exists()
    selection_record=dict(created_utc=now(),cache_filename_snapshot_started_utc=listed_at,
        selection_rule=plan['selection_rule'],samples=selection,no_validation_or_OOD_inputs=True)
    selection_record['identity_sha256']=digest(selection_record);write(BASE/'fit_selection.json',selection_record)
    matrix=torch.zeros(768,768,dtype=torch.float64);absolute=torch.zeros_like(matrix)
    delta_sum=torch.zeros(768,dtype=torch.float64);absolute_sum=torch.zeros_like(delta_sum)
    count=0;zero_windows=0;sources={};cache_rgb_hashes={}
    for ordinal,spec in enumerate(selection):
        features=[]
        for frame in [spec['frame'],spec['future_frame']]:
            views=[]
            for view in [0,1]:
                path=cache/f"train_e{spec['episode_index']}_f{frame}_v{view}.pt"
                assert spec['episode_index'] in train_ids and spec['episode_index'] not in validation
                raw=path.read_bytes();payload=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=False)
                assert payload['teacher_identity']==teacher_id
                feature=payload['feature'];assert feature.shape==(14,14,768) and feature.dtype==torch.bfloat16 and torch.isfinite(feature).all()
                sources[str(path)]=hashlib.sha256(raw).hexdigest();cache_rgb_hashes[str(path)]=payload['rgb_sha256']
                views.append(feature.reshape(196,768).double())
            features.append(torch.cat(views,dim=0))
        a,b=features;delta=b-a
        matrix.add_(delta.T@delta);delta_sum.add_(delta.sum(0))
        absolute.add_(a.T@a+b.T@b);absolute_sum.add_((a+b).sum(0));count+=len(delta)
        zero_windows+=int(float(delta.square().sum())==0)
        if (ordinal+1)%50==0:print(json.dumps(dict(fit_windows=ordinal+1,total_windows=616)),flush=True)
    mean_delta=delta_sum/count;cov=matrix/count-torch.outer(mean_delta,mean_delta);cov=(cov+cov.T)/2
    eigenvalues,eigenvectors=torch.linalg.eigh(cov);assert torch.isfinite(eigenvalues).all()
    assert float(eigenvalues[-1])>0 and float(eigenvalues[0])>=-1e-6*float(eigenvalues[-1])
    rank=plan['rank'];assert rank==32
    basis=eigenvectors[:,-rank:].flip(1).clone()
    for column in range(rank):
        pivot=basis[:,column].abs().argmax()
        if basis[pivot,column]<0:basis[:,column].neg_()
    basis=basis.float();orthogonality=float((basis.T@basis-torch.eye(rank)).abs().max());assert orthogonality<2e-6
    absolute/=2*count;absolute_mean=absolute_sum/(2*count)
    total_energy=float(absolute.trace());projected_energy=float((basis.double().T@absolute@basis.double()).trace())
    assert total_energy>0 and projected_energy>0
    explained=float(eigenvalues[-rank:].clamp_min(0).sum()/eigenvalues.clamp_min(0).sum())
    safe_storage.BASE=BASE;capacity=safe_storage.storage_check(25_000_000)
    OUTPUT.mkdir(parents=True,exist_ok=False);(BASE/'fit_results').symlink_to(OUTPUT,target_is_directory=True)
    basis_file=OUTPUT/'basis.pt'
    torch.save(dict(basis=basis,rank=rank,channel_dimension=768,delta_covariance=cov,
        absolute_second_moment=absolute,mean_delta=mean_delta,absolute_train_mean=absolute_mean,
        eigenvalues_descending=eigenvalues.flip(0),teacher_identity=identity,teacher_identity_hash=teacher_id,
        fit_plan_sha256=plan['identity_sha256'],selection_sha256=selection_record['identity_sha256'],
        transform='absolute F @ U; no absolute feature centering or per-image normalization added',
        fit_data='clean LIBERO10 training episodes only; current,+2RGB; two views',
        future_use='Loss-only proposed teacher transform; no policy built or trained'),basis_file)
    result=dict(status='completed_CPU_clean_basis_fit',utc=now(),CPU_job=os.environ['SLURM_JOB_ID'],
        fit_plan_sha256=plan['identity_sha256'],basis=str(basis_file),basis_sha256=sha(basis_file),
        basis_bytes=basis_file.stat().st_size,selection_sha256=selection_record['identity_sha256'],
        train_episodes=308,training_windows=616,train_patch_delta_observations=count,
        per_task_windows=dict(collections.Counter(s['task_index'] for s in selection)),zero_delta_windows=zero_windows,
        rank=rank,channel_dimension=768,orthogonality_max_error=orthogonality,
        centered_clean_delta_variance_retained_fraction=explained,
        absolute_train_energy_retained_fraction=projected_energy/total_energy,
        raw_absolute_energy_global_mean_fraction=float(absolute_mean.square().sum())/total_energy,
        projected_absolute_energy_global_mean_fraction=float((absolute_mean@basis.double()).square().sum())/projected_energy,
        target_source_hashes=sources,RGB_hashes=cache_rgb_hashes,teacher_identity_hash=teacher_id,
        role='Basis fitting on clean training data, not policy optimizer training. No validation or OOD feature read during fitting.',
        CPU_program_seconds=time.perf_counter()-started,storage_actual=capacity,
        no_new_teacher_encoding=True,new_policy_updates=0,new_rollouts=0,policy_training_admitted=False)
    write(OUTPUT/'summary.json',result)
    write(BASE/'fit_completed.json',dict(status='completed',utc=now(),CPU_job=os.environ['SLURM_JOB_ID'],
        basis_sha256=result['basis_sha256'],summary_sha256=sha(OUTPUT/'summary.json'),
        sources_only_clean_training_cache=True,new_policy_updates=0,new_rollouts=0))
    print(json.dumps({k:v for k,v in result.items() if k not in ['target_source_hashes','RGB_hashes','per_task_windows']},indent=2))


if __name__=='__main__':
    try:main()
    except Exception:
        import traceback
        write(BASE/'fit_failure.json',dict(status='failed_CPU_basis_fit_no_policy_impact',utc=now(),error=traceback.format_exc()))
        raise
