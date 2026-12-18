"""Evaluate a frozen clean-fit basis on all existing same-state feature pairs."""
from pathlib import Path
import collections
import csv
import hashlib
import io
import json
import os
import numpy as np
import torch
from torch.nn import functional as F
os.environ.setdefault('MPLCONFIGDIR','/tmp/researcher_v52_diagnostic')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from v33.common import ROOT,SHARED,digest,now,sha,write
from v34 import safe_storage

BASE=Path(__file__).resolve().parent
OUTPUT=SHARED/'assets/cosmos_visual_alignment/v52_clean_motion_subspace/diagnosis_attempt0'


def cosine(a,b):return float(F.cosine_similarity(a,b,dim=-1,eps=1e-8).mean())


def main():
    torch.set_num_threads(2)
    plan=json.loads((BASE/'diagnostic_plan.json').read_text())
    assert plan['identity_sha256']==digest({k:v for k,v in plan.items() if k!='identity_sha256'})
    for name,expected in plan['sources'].items():assert sha(ROOT/name)==expected,name
    completed=json.loads((BASE/'fit_completed.json').read_text());assert completed['status']=='completed'
    fit=json.loads((BASE/'fit_results/summary.json').read_text())
    assert sha(BASE/'fit_results/summary.json')==completed['summary_sha256']
    assert fit['rank']==32 and fit['train_episodes']==308 and fit['training_windows']==616
    assert fit['new_policy_updates']==0 and sha(fit['basis'])==completed['basis_sha256']
    artifact=torch.load(fit['basis'],map_location='cpu',weights_only=False);basis=artifact['basis']
    assert artifact['fit_plan_sha256']==plan['fit_plan_sha256'] and basis.shape==(768,32)
    old=json.loads((ROOT/'alignment/v43/revision_check_v2/result.json').read_text())
    assert old['status']=='completed' and old['teacher_identity']==artifact['teacher_identity']
    assert sha(old['measurements'])==old['measurements_sha256']
    pre=json.loads((ROOT/'alignment/v49/preflight_completed.json').read_text())
    old_rows=list(csv.DictReader(Path(old['measurements']).open()))
    old_keyed={(r['pair_id'],r['camera'],int(r['RGB_offset'])):r for r in old_rows}
    features={};source_hashes={}
    folder=Path(old['measurements']).parent/'features'
    def load(key):
        if key not in features:
            path=folder/(key+'.pt');raw=path.read_bytes();value=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=False)
            current_sha=hashlib.sha256(raw).hexdigest();assert current_sha==pre['reference_feature_sources'][key]['sha256']
            assert value['RGB_sha256']==key and value['teacher_identity']==artifact['teacher_identity']
            assert value['role']=='evaluation only, never a training target cache'
            feature=value['feature'].float();assert feature.shape==(196,768) and torch.isfinite(feature).all()
            features[key]=dict(raw=feature,motion32=feature@basis);source_hashes[str(path)]=current_sha
        return features[key]
    rows=[];samples=[];raw_max_error=0.
    for pair in plan['pairs']:
        path=ROOT/pair['npz'];assert sha(path)==pair['sha256']
        with np.load(path,allow_pickle=False) as arrays:
            for a,b in [('clean_states','perturbed_states'),('proprio','perturbed_proprio'),('camera_geometry','perturbed_camera_geometry')]:
                assert np.array_equal(arrays[a],arrays[b])
            clean,ood=arrays['clean_rgb'],arrays['perturbed_rgb'];assert clean.shape==ood.shape==(5,2,256,256,3)
            keys=[[[(hashlib.sha256(np.ascontiguousarray(image[t,v]).tobytes()).hexdigest())
                     for v in range(2)] for t in range(5)] for image in [clean,ood]]
            for t,offset in enumerate([0,2,4,6,8]):
                for view,camera in enumerate(['external','wrist']):
                    ca,cb=keys[0][t][view],keys[1][t][view]
                    sample=dict(pair_id=pair['pair_id'],task_index=pair['task_index'],category=pair['category'],
                        camera=camera,RGB_offset=offset,clean=ca,ood=cb,
                        RGB_unchanged=bool(np.array_equal(clean[t,view],ood[t,view])))
                    samples.append(sample);a0,b0=load(keys[0][0][view]),load(keys[1][0][view])
                    for representation in ['raw','motion32']:
                        a,b=load(ca)[representation],load(cb)[representation];difference=(b-a).norm()
                        row=dict(representation=representation,**{k:sample[k] for k in ['pair_id','task_index','category','camera','RGB_offset','RGB_unchanged']},
                            patch_cosine=cosine(a,b),pooled_feature_cosine=cosine(a.mean(0)[None],b.mean(0)[None]),
                            zero_norm_patches=int((a.norm(dim=-1)<=1e-8).sum()),
                            delta_error_over_clean_change=None,absolute_error_over_same_clean_change=None)
                        if t:
                            da,db=a-a0[representation],b-b0[representation];norm=da.norm()
                            if norm>1e-8:
                                row.update(delta_error_over_clean_change=float((db-da).norm()/norm),
                                    absolute_error_over_same_clean_change=float(difference/norm))
                        if representation=='raw':
                            reference=old_keyed[(pair['pair_id'],camera,offset)]
                            for metric in ['patch_cosine','pooled_feature_cosine','delta_error_over_clean_change','absolute_error_over_same_clean_change']:
                                if row[metric] is None:assert reference.get(metric) in ['',None]
                                else:
                                    error=abs(row[metric]-float(reference[metric]));raw_max_error=max(raw_max_error,error)
                                    assert error<=1e-5*(1+abs(float(reference[metric]))),metric
                        rows.append(row)
    assert len(rows)==600 and len(samples)==300 and len(features)==350
    keyed={(r['representation'],r['pair_id'],r['camera'],r['RGB_offset']):r for r in rows}
    comparisons=[]
    for category in ['Light Conditions','Background Textures','Sensor Noise']:
        for camera in ['both','external','wrist']:
            record=dict(category=category,camera=camera)
            for representation in ['raw','motion32']:
                selected=[r for r in rows if r['representation']==representation and r['category']==category and (camera=='both' or r['camera']==camera)]
                metrics={}
                for metric in ['patch_cosine','pooled_feature_cosine','delta_error_over_clean_change','absolute_error_over_same_clean_change']:
                    groups=collections.defaultdict(list)
                    for r in selected:
                        other=keyed[('motion32' if representation=='raw' else 'raw',r['pair_id'],r['camera'],r['RGB_offset'])]
                        if r[metric] is not None and other[metric] is not None:groups[r['task_index']].append(r[metric])
                    metrics[metric]=float(np.mean([np.mean(v) for v in groups.values()])) if groups else None
                    metrics[metric+'_paired_rows']=sum(map(len,groups.values()));metrics[metric+'_tasks']=len(groups)
                metrics['own_delta_available_rows']=sum(r['delta_error_over_clean_change'] is not None for r in selected)
                metrics['zero_norm_patches']=sum(r['zero_norm_patches'] for r in selected)
                record[representation]=metrics
            comparisons.append(record)
    retrieval=[]
    for representation in ['raw','motion32']:
        pooled={k:F.normalize(v[representation].mean(0),dim=0) for k,v in features.items()}
        for sample in samples:
            correct=float(pooled[sample['clean']]@pooled[sample['ood']])
            others=[s for s in samples if all(s[k]==sample[k] for k in ['category','camera','RGB_offset']) and s['task_index']!=sample['task_index']]
            assert len(others)==9
            wrong=[float(pooled[s['clean']]@pooled[sample['ood']]) for s in others]
            retrieval.append(dict(representation=representation,**sample,correct_cosine=correct,
                mean_wrong_cosine=float(np.mean(wrong)),margin=correct-float(np.mean(wrong)),
                correct_beats_all_wrong=bool(correct>max(wrong)),duplicate_negative_RGB=any(s['clean']==sample['clean'] for s in others)))
    retrieval_summary=[]
    for representation in ['raw','motion32']:
        for category in ['Light Conditions','Background Textures','Sensor Noise']:
            for camera in ['external','wrist']:
                selected=[r for r in retrieval if r['representation']==representation and r['category']==category and r['camera']==camera];assert len(selected)==50
                retrieval_summary.append(dict(representation=representation,category=category,camera=camera,correlated_rows=50,
                    independent_tasks=10,top1_correct=sum(r['correct_beats_all_wrong'] for r in selected),
                    mean_margin=float(np.mean([r['margin'] for r in selected])),unchanged_RGB_rows=sum(r['RGB_unchanged'] for r in selected)))
    safe_storage.BASE=BASE;safe_storage.storage_check(5_000_000)
    OUTPUT.mkdir(parents=True,exist_ok=False);(BASE/'diagnostic_results').symlink_to(OUTPUT,target_is_directory=True)
    for name,values in [('measurements',rows),('paired_retrieval',retrieval)]:
        with (OUTPUT/(name+'.csv')).open('w') as stream:
            w=csv.DictWriter(stream,fieldnames=list(values[0]));w.writeheader();w.writerows(values)
    fig,axes=plt.subplots(2,3,figsize=(12,6),layout='constrained')
    for col,(category,title) in enumerate(zip(['Light Conditions','Background Textures','Sensor Noise'],['Light','Background','Sensor'])):
        for row,metric in enumerate(['absolute_error_over_same_clean_change','delta_error_over_clean_change']):
            axis=axes[row,col]
            for i,(representation,label,color) in enumerate([('raw','Raw Theia','#64748b'),('motion32','Clean motion subspace32','#2563eb')]):
                values=[next(r for r in comparisons if r['category']==category and r['camera']==camera)[representation][metric] for camera in ['external','wrist']]
                axis.bar(np.arange(2)+(i-.5)*.32,[np.nan if x is None else x for x in values],width=.32,label=label,color=color)
            axis.set(title=title if row==0 else '',xticks=[0,1],xticklabels=['External','Wrist'],ylabel='Abs error / clean change' if row==0 else 'Delta error / clean change')
            axis.spines[['top','right']].set_visible(False)
    axes[0,0].legend(fontsize=7)
    fig.suptitle('Frozen clean-fit subspace · existing same-state pairs only · no policy / OOD success result',fontsize=10)
    for extension in ['png','pdf']:fig.savefig(OUTPUT/f'comparison.{extension}',dpi=160)
    plt.close(fig)
    result=dict(status='completed_CPU_frozen_basis_diagnostic',utc=now(),CPU_job=os.environ['SLURM_JOB_ID'],
        diagnostic_plan_sha256=plan['identity_sha256'],basis_sha256=fit['basis_sha256'],comparisons=comparisons,
        paired_retrieval=retrieval_summary,feature_sources_sha256=source_hashes,raw_metric_reproduction_max_error=raw_max_error,
        rows=600,unique_existing_eval_feature_files=350,new_teacher_encodings=0,new_policy_updates=0,new_rollouts=0,
        basis_fit_exclusively_clean_train=True,policy_training_admitted=False,
        limitations='Rank32 fixed before this diagnosis. Same exposed30 short-start-window pairs/10tasks. Time/view rows correlated; matching is not semantic accuracy. Sensor wrist RGB unchanged. Dimensions differ; compare errors normalized by own clean changes, not MSE. Projection may remove useful policy information; no OOD control claim.')
    write(OUTPUT/'summary.json',result)
    write(BASE/'diagnostic_completed.json',dict(status='completed',utc=now(),CPU_job=os.environ['SLURM_JOB_ID'],
        summary_sha256=sha(OUTPUT/'summary.json'),figure=str(OUTPUT/'comparison.png'),actual_figure_review='pending',policy_training_admitted=False))
    print(json.dumps(dict(status='completed',comparisons=comparisons,retrieval=retrieval_summary),indent=2))


if __name__=='__main__':
    try:main()
    except Exception:
        import traceback
        write(BASE/'diagnostic_failure.json',dict(status='failed_CPU_diagnostic_no_policy_impact',utc=now(),error=traceback.format_exc()))
        raise
