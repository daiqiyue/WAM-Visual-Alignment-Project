"""CPU-only check that the actual 16-step anchor changes registered parameters.

This is an early optimizer-trajectory check, not an OOD/representation benefit
claim. All common and16-step checkpoints are fixed before reading their values.
"""
from collections import Counter
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import time

from policy_reference_alignment.common import BASE,ROOT,ARMS,read,write,sha,digest,done

HERE=Path(__file__).resolve().parent
COUNTS=dict(video_lora=3440640,bridge=4244480,action_query_lora=196608,action_value_lora=278528)


def prepare():
    assert not (HERE/'plan.json').exists()
    config=read(BASE/'CONFIG_LOCK.json');q=read(BASE/'qualification_verified.json');done(q['audit_job'])
    previous=read(ROOT/'alignment/native_kv_weight_followup/qualification_gpu_completed.json')
    done(previous['job']);old=read(previous['path'])['results']['matched_native']
    assert sha(previous['path'])==previous['sha256']
    assert old['initial_fingerprint']==config['common_start']['fingerprint']
    assert old['retained_new_updates']==16 and old['old_native_prefix_exact']
    points=dict(common=dict(step=10000,receipt=config['common_start']['receipt'],fingerprint=config['common_start']['fingerprint']),
                native16=dict(step=10016,receipt=old['checkpoint'],fingerprint=old['checkpoint_fingerprint']))
    for arm in ARMS:
        r=q['results'][arm]
        assert r['initial_fingerprint']==config['common_start']['fingerprint'] and r['retained_new_updates']==16
        points[arm]=dict(step=10016,receipt=r['checkpoint'],fingerprint=r['checkpoint_fingerprint'])
    files=[Path(__file__),HERE/'CPU.sbatch',BASE/'CONFIG_LOCK.json',BASE/'qualification_verified.json',
           Path(previous['path']),ROOT/'alignment/native_kv_alignment_followup/checkpoint_effect.py']
    plan=dict(created_utc=datetime.now(timezone.utc).isoformat(),points=points,
              sources={str(p):sha(p) for p in files},parameter_counts=COUNTS,
              contrasts=[['reference_control','native16'],['reference_and_KV','reference_control'],['reference_and_KV','native16']],
              selection='All four fixed common/16-step states, all336 trainable tensors; no outcome-dependent selection.',
              scope='Raw FP32 parameter trajectory differences after16 updates, including ordinary-loss/AdamW interactions. Not isolated anchor gradients, effective LoRA weights, BF16 features, sampled actions, convergence or control benefit.')
    plan['identity_sha256']=digest(plan);write(HERE/'plan.json',plan)


def run():
    assert os.environ['SLURM_JOB_ID'].isdecimal() and not os.environ.get('CUDA_VISIBLE_DEVICES')
    start=time.monotonic();p=read(HERE/'plan.json')
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert all(sha(path)==expected for path,expected in p['sources'].items())
    import torch
    from native_kv_alignment_followup.checkpoint_effect import load,fingerprint,group
    torch.set_num_threads(1);params={}
    for label,point in p['points'].items():
        x=load(point['receipt']);values=x['parameters']
        assert x['step']==point['step'] and fingerprint(values)==point['fingerprint']
        counts=Counter()
        for name,value in values.items():
            assert value.dtype==torch.float32 and torch.isfinite(value).all()
            counts[group(name)]+=value.numel()
        assert dict(counts)==COUNTS and len(values)==336
        params[label]=values;del x
    results={}
    for candidate,control in p['contrasts']:
        groups={g:dict(elements=0,changed_elements=0,condition_squared_l2=0.,native16_update_squared_l2=0.,max_abs_difference=0.) for g in COUNTS}
        for name,common in params['common'].items():
            a,b=params[candidate][name],params[control][name]
            delta=a.double()-b.double();native=params['native16'][name].double()-common.double()
            r=groups[group(name)];r['elements']+=a.numel();r['changed_elements']+=int((a!=b).sum())
            r['condition_squared_l2']+=float(delta.square().sum());r['native16_update_squared_l2']+=float(native.square().sum())
            r['max_abs_difference']=max(r['max_abs_difference'],float(delta.abs().max()))
        for g,r in groups.items():
            r['condition_rms']=(r['condition_squared_l2']/r['elements'])**.5
            r['changed_fraction']=r['changed_elements']/r['elements']
            r['condition_to_native16_update_l2']=(r['condition_squared_l2']/r['native16_update_squared_l2'])**.5 if r['native16_update_squared_l2'] else None
            assert r['changed_elements']>0, (candidate,control,g,'No actual16-step registered parameter difference')
        results[candidate+'_minus_'+control]=groups
    out=HERE/('CPU_'+os.environ['SLURM_JOB_ID']);out.mkdir()
    (out/'source_at_execution.py').write_bytes(Path(__file__).read_bytes())
    result=dict(status='completed',CPU_job=os.environ['SLURM_JOB_ID'],plan=p['identity_sha256'],
                elapsed_seconds=time.monotonic()-start,results=results,scope=p['scope'],
                optimizer_updates=0,GPU_calls=0,new_rollouts=0,Shared_writes=0)
    write(out/'summary.json',result)
    lines=['# 16步真实参数变化检查（CPU）','',
           '固定common10k、原生16步与两组新16步checkpoint，全部336个FP32张量/8,160,256参数的SHA及指纹通过。',
           '仅核查已加入的约束和对齐是否影响实际注册参数；不是控制收益或充分训练证据。','',
           '| 对比 | 模块 | 不同元素数 | 参数差RMS | 参数差/原生16步更新L2 |','|---|---|---:|---:|---:|']
    for label,groups in results.items():
        for g,r in groups.items():lines.append(f"| {label} | {g} | {r['changed_elements']}/{r['elements']} | {r['condition_rms']:.6g} | {r['condition_to_native16_update_l2']:.6g} |")
    lines+=['','这些是FP32 LoRA因子/bridge原始参数的累积轨迹差，不是有效B@A矩阵、BF16表示或动作变化。不得据此选择新参数或宣称OOD收益。固定5000及全部开发案例计划保持。']
    (out/'findings.md').write_text('\n'.join(lines)+'\n')
    write(HERE/'LATEST.json',dict(status='completed',CPU_job=os.environ['SLURM_JOB_ID'],summary=str(out/'summary.json'),sha256=sha(out/'summary.json'),report=str(out/'findings.md')))
    print('ACTUAL_PAIRED16_PARAMETER_EFFECT_CHECKED',out,flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=('prepare','run'));args=parser.parse_args()
    {'prepare':prepare,'run':run}[args.stage]()
