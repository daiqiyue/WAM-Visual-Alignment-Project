"""Only completed, action/physics/source-verified new outcomes enter results."""
import argparse,csv,json,os
import numpy as np
from v33.common import write,sha,now
from .common import BASE,ASSETS,FAMILY,checked_plan
from .inference import pinned_model
from .audit import read,check_trial
from .timing import checked_seconds


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--scope',choices=['clean','full'],required=True);args=parser.parse_args()
    assert not os.environ.get('CUDA_VISIBLE_DEVICES');execution,protocol=checked_plan()
    _,model=pinned_model('fresh_head');rows=[];provenance=[]
    for shard in ([0] if args.scope=='clean' else range(7)):
        folder=BASE/'evaluation/fresh_head'/f'shard{shard}';s=read(folder/'status.json');c=read(folder/'inference_contract.json')
        assert s['status']=='completed' and s['completed_trials']==len(s['results'])==20
        assert s['execution_plan_sha256']==execution['identity_sha256'] and s['protocol_sha256']==protocol['identity_sha256']
        assert s['checkpoint_sha256']==c['checkpoint_sha256']==model['sha256']
        assert c['family']==FAMILY and c['head_parameters']==6538088 and c['new_head_fully_trained']
        assert c['current_RGB_only'] and c['future_noise_latent_slots_present'] and c['teacher_objects_absent']
        assert c['training_feature_cache_built_for_inference'] is False and c['pre_freeze_and_frozen_physical_actions_exact']
        assert c['predicted32_branch_absent'] and c['video_encoder_frozen'] and not c['online_teacher']
        assert s['renderer_probe']['all_four_exact'] and s['renderer_probe']['policy_actions']==0
        cases=protocol['cases'][20*shard:20*(shard+1)]
        assert {r['case_id'] for r in s['results']}=={r['case_id'] for r in cases}
        for case in cases:
            dest=ASSETS/'rollouts/fresh_head'/case['suite']/case['case_id'];row=check_trial(dest,case,model,protocol['identity_sha256'])
            recorded=next(r for r in s['results'] if r['case_id']==case['case_id'])
            assert int(recorded['success'])==row['success'] and recorded['steps']==row['steps']
            timing=checked_seconds(read(dest/'policy_timing.json'),row['action_chunks'])
            row.update(actual_GPU_job=read(dest/'metadata.json')['job_id'],shard=shard,policy_timing_available=timing is not None,
                mean_policy_chunk_seconds=float(np.mean(timing)) if timing is not None else None)
            rows.append(row)
        provenance.append(dict(shard=shard,GPU_job=s['GPU_job'],status_sha256=sha(folder/'status.json'),
            inference_sha256=sha(folder/'inference_contract.json'),peak_allocated_bytes=s['peak_torch_allocated_bytes']))
    n=20 if args.scope=='clean' else 140
    assert len(rows)==len({r['case_id'] for r in rows})==n
    ledger=read(BASE/'budget.json');assert not ledger['active'] and len(ledger['history'])==n
    categories=['Clean'] if args.scope=='clean' else ['Clean','Light Conditions','Background Textures','Sensor Noise','OOD']
    rates=[]
    for category in categories:
        part=[r for r in rows if r['suite']=='plus'] if category=='OOD' else [r for r in rows if r['category']==category]
        rates.append(dict(arm='fresh_head',category=category,successes=sum(r['success'] for r in part),trials=len(part),rate=sum(r['success'] for r in part)/len(part)))
    out=BASE/(args.scope+'_results');assert not out.exists();out.mkdir()
    for name,values in [('rollouts.csv',rows),('rates.csv',rates)]:
        with (out/name).open('w') as f:w=csv.DictWriter(f,fieldnames=list(values[0]));w.writeheader();w.writerows(values)
    result=dict(status='completed_'+args.scope+'_fresh_head_development_CPU_verified',utc=now(),CPU_job=os.environ['SLURM_JOB_ID'],
        execution_plan_sha256=execution['identity_sha256'],protocol_sha256=protocol['identity_sha256'],valid_rollouts=n,
        rates=rates,provenance=provenance,checkpoint_step=20000,checkpoint_sha256=model['sha256'],new_training_updates=0,
        online_teacher=False,automatic_OOD_admission=False,minimum_clean_successes_for_OOD=execution['minimum_clean_successes_for_OOD'],
        scope='One fresh-head seed; exposedLIBERO10/Long devsubset, not fullPlus/unseenfinal. Different head/freeze/training from native baseline, no single-loss causal claim.')
    write(out/'summary.json',result)
    write(BASE/(args.scope+'_completed.json'),dict(status=result['status'],summary=str(out/'summary.json'),sha256=sha(out/'summary.json')))
    print(json.dumps(rates),flush=True)


if __name__=='__main__':main()
