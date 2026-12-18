"""New clean/full tables only after all expected actual outcomes are verified."""
import argparse,json,os,csv
from pathlib import Path
import numpy as np
from v33.common import write,sha,now
from v94_parallel_predictive_evaluation.full_results.audit import cluster_interval
from .common import BASE,ASSETS,checked_plan
from .inference import ARMS,pinned_model
from .audit import read,check_trial,paired
from .timing import checked_seconds


def main():
    a=argparse.ArgumentParser();a.add_argument('--scope',choices=['clean','full'],required=True);args=a.parse_args()
    assert not os.environ.get('CUDA_VISIBLE_DEVICES');execution,protocol=checked_plan()
    rows=[];provenance=[];selected_steps={};shards=[0] if args.scope=='clean' else list(range(7))
    for arm in ARMS:
        _,model=pinned_model(arm);selected_steps[arm]=model['step']
        for shard in shards:
            folder=BASE/'evaluation'/arm/f'shard{shard}';s=read(folder/'status.json');contract=read(folder/'inference_contract.json')
            assert s['status']=='completed' and s['completed_trials']==len(s['results'])==20
            assert s['execution_plan_sha256']==execution['identity_sha256'] and s['protocol_sha256']==protocol['identity_sha256']
            assert s['checkpoint_sha256']==contract['checkpoint_sha256']==model['sha256']
            assert contract['family']=='v110_action_key_selected' and contract['strict_FP32_trainable_tensors']==336
            assert contract['current_RGB_only'] and contract['future_noise_latent_slots_present'] and contract['action_key_training_cache_absent'] and contract['teacher_objects_absent'] and contract['pre_freeze_and_frozen_physical_actions_exact']
            assert contract['original_native784_retained'] and contract['predicted32_branch_absent']
            assert not contract['online_teacher'] and not s['online_teacher']
            assert s['renderer_probe']['all_four_exact'] and s['renderer_probe']['policy_actions']==0
            cases=protocol['cases'][20*shard:20*(shard+1)]
            assert {r['case_id'] for r in s['results']}=={c['case_id'] for c in cases}
            for case in cases:
                dest=ASSETS/'rollouts'/arm/case['suite']/case['case_id'];row=check_trial(dest,case,model,protocol['identity_sha256'])
                recorded=next(r for r in s['results'] if r['case_id']==case['case_id']);assert int(recorded['success'])==row['success'] and recorded['steps']==row['steps']
                timing=checked_seconds(read(dest/'policy_timing.json'),row['action_chunks'])
                row.update(actual_GPU_job=read(dest/'metadata.json')['job_id'],shard=shard,
                    policy_timing_available=timing is not None,
                    mean_policy_chunk_seconds=float(np.mean(timing)) if timing is not None else None)
                rows.append(row)
            provenance.append(dict(arm=arm,shard=shard,GPU_job=s['GPU_job'],status_sha256=sha(folder/'status.json'),
                inference_sha256=sha(folder/'inference_contract.json'),peak_allocated_bytes=s['peak_torch_allocated_bytes']))
    n=60 if args.scope=='clean' else 420
    assert len(rows)==len({(r['arm'],r['case_id']) for r in rows})==n
    ledger=read(BASE/'budget.json');assert not ledger['active'] and len(ledger['history'])==len({r['key'] for r in ledger['history']})==n
    categories=['Clean'] if args.scope=='clean' else ['Clean','Light Conditions','Background Textures','Sensor Noise','OOD']
    rates=[];contrasts=[]
    for category in categories:
        subset=[r for r in rows if r['suite']=='plus'] if category=='OOD' else [r for r in rows if r['category']==category]
        for arm in ARMS:
            part=[r for r in subset if r['arm']==arm]
            rates.append(dict(arm=arm,category=category,successes=sum(r['success'] for r in part),trials=len(part),rate=sum(r['success'] for r in part)/len(part)))
        for ref,arm in [('none','current'),('none','future'),('current','future')]:
            c=paired(subset,ref,arm);c.update(category=category,task_bootstrap_descriptive95_pp=cluster_interval(subset,ref,arm));contrasts.append(c)
    out=BASE/(args.scope+'_results');assert not out.exists();out.mkdir()
    for name,values in [('rollouts.csv',rows),('rates.csv',rates)]:
        with (out/name).open('w') as f:w=csv.DictWriter(f,fieldnames=list(values[0]));w.writeheader();w.writerows(values)
    result=dict(status='completed_'+args.scope+'_action_key_selected_development_CPU_verified',utc=now(),CPU_job=os.environ.get('SLURM_JOB_ID'),
        execution_plan_sha256=execution['identity_sha256'],protocol_sha256=protocol['identity_sha256'],valid_rollouts=n,rates=rates,contrasts=contrasts,
        provenance=provenance,selected_checkpoint_steps=selected_steps,full_training_budget_steps=20000,new_training_updates=0,online_teacher=False,automatic_OOD_admission=False,
        rollout_timing_available=sum(r['policy_timing_available'] for r in rows),
        missing_timing_rule='Unavailable timing never imputed or used to rerun a valid success/step-limit failure',
        scope='Single training seed0, exposedLIBERO10/Long devsubset, not fullPlus/unseenfinal; descriptive10taskbootstrap, not universal significance.')
    write(out/'summary.json',result)
    lines=['# 动作key关系对齐：20k训练后验证选点开发评测','','全部计分案例先核验实际动作、初始图像/物理状态、权重、counter/RNG及来源。','','| 条件 | 类别 | 成功 |','|---|---|---:|']
    for r in rates:lines.append(f"| {r['arm']} | {r['category']} | {r['successes']}/{r['trials']} ({100*r['rate']:.1f}%) |")
    lines+=['','单seed已暴露开发子集；不是完整Plus或未见final。KL/动作变化不直接证明鲁棒性；配对胜负、任务bootstrap及全部案例另存。未自动准入OOD或续训。']
    (out/'findings.md').write_text('\n'.join(lines)+'\n')
    write(BASE/(args.scope+'_completed.json'),dict(status=result['status'],summary=str(out/'summary.json'),sha256=sha(out/'summary.json')))
    print(json.dumps(rates),flush=True)


if __name__=='__main__':main()
