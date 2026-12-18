"""Aggregate only after all three fixed clean shards really completed."""
import csv
import json
import os
from pathlib import Path
from v33.common import ROOT,write,sha,digest,now
from v94_parallel_predictive_evaluation.common import BASE,ASSETS,checked_plan
from .audit import check_trial,paired,read

AUDIT=Path(__file__).resolve().parent


def audit_plan():
    p=read(AUDIT/'plan.json')
    assert digest({k:v for k,v in p.items() if k!='identity_sha256'})==p['identity_sha256']
    for name,h in p['sources'].items():assert sha(ROOT/name)==h,name
    return p


def main():
    analysis=audit_plan();execution,protocol=checked_plan()
    assert analysis['execution_plan_sha256']==execution['identity_sha256']
    cpu=read(AUDIT/'CPU_verified.json')
    assert cpu['status']=='completed_actual_fixture_and_rejection_tests' and cpu['plan_sha256']==analysis['identity_sha256']
    training=read(ROOT/'alignment/v93_parallel_predictive_main/completed.json')
    assert training['status']=='completed_all3_fixed5000_GPU_CPU_verified'
    assert training['plan_sha256']==execution['training_plan_sha256']
    cases=protocol['cases'][:20];assert all(c['suite']=='clean' for c in cases)
    rows=[];provenance={};counts=[]
    for arm in ['none','current','future']:
        result=next(r for r in training['results'] if r['arm']==arm)
        assert result['updates']==result['selected_evaluation_step']==5000
        point=next(c for c in result['checkpoints'] if c['step']==5000)['receipt']
        assert point['exact_training_resume_available'] and sha(point['path'])==point['sha256']
        model=dict(arm=arm,sha256=point['sha256'])
        shard=BASE/'evaluation'/arm/'shard0';status=read(shard/'status.json')
        assert status['status']=='completed' and status['completed_trials']==20
        assert status['execution_plan_sha256']==execution['identity_sha256']
        assert status['protocol_sha256']==protocol['identity_sha256'] and status['checkpoint_sha256']==model['sha256']
        assert len(status['results'])==20 and {r['case_id'] for r in status['results']}=={c['case_id'] for c in cases}
        contract=read(shard/'inference_contract.json')
        assert contract['status']=='completed_real_deployment_restore' and contract['checkpoint_step']==5000
        assert contract['checkpoint_sha256']==model['sha256'] and contract['teacher_and_loss_heads_removed']
        assert contract['loss_head_removal_physical_actions_exact'] and not contract['online_teacher']
        probe=status['renderer_probe'];assert probe['all_four_exact'] and probe['policy_actions']==0
        for case in cases:
            row=check_trial(ASSETS/'rollouts'/arm/'clean'/case['case_id'],case,model,protocol['identity_sha256'])
            reported=next(r for r in status['results'] if r['case_id']==case['case_id'])
            assert row['success']==int(reported['success']) and row['steps']==reported['steps']
            rows.append(row)
        provenance[arm]=dict(checkpoint_sha256=model['sha256'],status_sha256=sha(shard/'status.json'),
            inference_contract_sha256=sha(shard/'inference_contract.json'),GPU_job=status['GPU_job'])
        selected=[r for r in rows if r['arm']==arm]
        counts.append(dict(arm=arm,successes=sum(r['success'] for r in selected),trials=20,
            rate=sum(r['success'] for r in selected)/20))
    assert len(rows)==len({(r['arm'],r['case_id']) for r in rows})==60
    contrasts=[paired(rows,'none','current'),paired(rows,'none','future'),paired(rows,'current','future')]
    historical=read(ROOT/'alignment/v80_native7500_evaluation/results/summary.json')
    native=[r for r in historical['rates'] if r['category']=='Clean']
    assert len(native)==3 and all(r['successes']==r['trials']==20 for r in native)
    out=BASE/'clean_results';assert not out.exists();out.mkdir()
    with (out/'rollouts.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    summary=dict(status='completed_all60_fixed5000_clean_development_verified',utc=now(),CPU_job=os.environ.get('SLURM_JOB_ID'),
        plan_sha256=analysis['identity_sha256'],execution_plan_sha256=execution['identity_sha256'],protocol_sha256=protocol['identity_sha256'],
        provenance=provenance,counts=counts,contrasts=contrasts,valid_rollouts=60,new_training_updates=0,
        scope='One seed;20 previously exposed LIBERO10/Long clean development cases. No new OOD result or unseen-final claim.',
        historical_native7500_clean=native,historical_reference_is_different_architecture_budget=True,
        all3_match_historical_clean_count=all(r['successes']==20 for r in counts),
        OOD_admission_written=False,automatic_training=False)
    write(out/'summary.json',summary)
    lines=['# 新独立预测读取：固定5000 clean开发结果','','全部结果先通过来源、实际动作数组和起点字段核查；真实超时失败保留。','','| 模型 | Clean |','|---|---:|']
    for r in counts:lines.append(f"| {r['arm']} | {r['successes']}/20 ({100*r['rate']:.1f}%) |")
    lines+=['','历史native7500三组各20/20，仅为不同结构/预算的历史参照。新三臂才是本轮匹配比较。','']
    for c in contrasts:lines.append(f"- {c['arm']} 相对 {c['reference_arm']}：{len(c['wins'])}胜、{len(c['losses'])}负，净{c['net_percentage_points']:+.1f}个百分点；完整case IDs在summary.json。")
    lines+=['','一个seed、十任务各两个已暴露起点。没有新OOD成绩，不能推断鲁棒性；20/20也不能外推普遍100%。没有自动写OOD准入或提交续训。']
    (out/'findings.md').write_text('\n'.join(lines)+'\n')
    write(BASE/'clean_completed.json',dict(status=summary['status'],summary=str(out/'summary.json'),sha256=sha(out/'summary.json')))
    print(json.dumps(counts),flush=True)


if __name__=='__main__':main()
