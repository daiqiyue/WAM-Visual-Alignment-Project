"""Report fixed common-initialization context separately from the locked 2x2.

The 10k starting policy has unequal continuation budget and previously exposed
development outcomes. Its comparison is descriptive, not a matched causal test.
"""
import argparse
import csv
from datetime import datetime, timezone
import os
from pathlib import Path
from policy_reference_alignment.common import BASE, ROOT, ARMS, read, write, sha, digest, done

HERE = Path(__file__).resolve().parent
PARENT = ROOT/'alignment/v184_query_free_wrist_policy/development/verified_paired_10k_clean20_plus120.json'
OLD = ROOT/'alignment/native_kv_weight_followup/development/summary.json'
GROUPS = ('Clean', 'OOD', 'Light Conditions', 'Background Textures', 'Sensor Noise')
LABELS = {'common_v184_10000':'Common initialization (10k)',
          'contact_native_15k':'Continuation control (15k)',
          'kv_weight_stronger':'K/V alignment (15k)',
          'reference_control':'Fixed reference (15k)',
          'reference_and_KV':'Fixed reference + K/V (15k)'}


def prepare():
    assert not (HERE/'plan.json').exists()
    files=[Path(__file__), HERE/'CPU.sbatch', PARENT, OLD, BASE/'baseline_lineage/summary.json',
           BASE/'development_contract.json', BASE/'REPORT_SOURCE_LOCK.json',
           BASE/'training_plans/reference_control.json', BASE/'training_plans/reference_and_KV.json',
           ROOT/'alignment/v94_parallel_predictive_evaluation/result_audit/audit.py',
           ROOT/'alignment/v94_parallel_predictive_evaluation/full_results/audit.py']
    plan=dict(utc=datetime.now(timezone.utc).isoformat(), groups=list(GROUPS),
       common_global_step=10000, continuation_global_step=15000,
       new_results_available_at_lock=False,
       comparison='All fixed cases. Common initialization is unequal-budget descriptive context; primary causal contrast remains reference_and_KV versus reference_control.',
       new_training_updates=0,new_rollouts=0,GPU_calls=0,
       sources={str(p.relative_to(ROOT)):sha(p) for p in files})
    plan['identity_sha256']=digest(plan);write(HERE/'plan.json',plan)


def main(final):
    assert os.environ['SLURM_JOB_ID'].isdecimal() and not os.environ.get('CUDA_VISIBLE_DEVICES')
    plan=read(HERE/'plan.json')
    assert plan['identity_sha256']==digest({k:v for k,v in plan.items() if k!='identity_sha256'})
    assert all(sha(ROOT/path)==expected for path,expected in plan['sources'].items())
    from v94_parallel_predictive_evaluation.result_audit.audit import paired
    from v94_parallel_predictive_evaluation.full_results.audit import cluster_interval
    contract=read(BASE/'development_contract.json')
    parent=read(PARENT); common=read(BASE/'training_plans/reference_control.json')['initialization']['receipt']['sha256']
    assert parent['checkpoints']['candidate']==common
    rows=[dict(case_id=r['case_id'],task_index=r['task_index'],category=r['category'],suite=r['suite'],
        arm='common_v184_10000',success=r['candidate'],steps=r['candidate_steps'],
        checkpoint_sha256=common,protocol_sha256=r['protocol_sha256'],source=str(PARENT)) for r in parent['rows']]
    old=read(OLD)
    for arm in ('contact_native_15k','kv_weight_stronger'):
        rows.extend(dict(r) for r in old['rows'] if r['arm']==arm)
    inputs={str(PARENT):sha(PARENT),str(OLD):sha(OLD)}
    if final:
        pointer=read(BASE/'reports/LATEST.json');done(pointer['cpu_job'])
        source=Path(pointer['path']);assert sha(source)==pointer['sha256']
        result=read(source);assert result['status']=='completed' and result['new_rollouts']==280
        inputs[str(source)]=sha(source)
        for arm in ARMS:
            audit=read(BASE/f'{arm}_training_verified.json');done(audit['audit_job'])
            assert audit['completed'] and audit['result']['step']==15000
            path=BASE/'evaluations'/arm/'development/summary.json';r=read(path)
            selected=[dict(x) for x in r['rows'] if x['arm']==arm]
            assert all(x['checkpoint_sha256']==audit['result']['checkpoint']['sha256'] for x in selected)
            inputs[str(path)]=sha(path);rows.extend(selected)
    expected_arms=list(LABELS) if final else list(LABELS)[:3]
    for arm in expected_arms:
        selected=[r for r in rows if r['arm']==arm]
        assert [r['case_id'] for r in selected]==contract['case_ids']
        assert len(selected)==140 and all(r['protocol_sha256']==contract['protocol_sha256'] for r in selected)
        reference={r['case_id']:r for r in rows if r['arm']=='common_v184_10000'}
        assert all((r['task_index'],r['category'],r['suite'])==
            tuple(reference[r['case_id']][key] for key in ('task_index','category','suite')) for r in selected)
    rates=[];contrasts={}
    for group in GROUPS:
        selected=[r for r in rows if r['category']==group or (group=='OOD' and r['suite']=='plus')]
        contrasts[group]={}
        for arm in expected_arms:
            group_rows=[r for r in selected if r['arm']==arm]
            count=20 if group=='Clean' else 120 if group=='OOD' else 40
            assert len(group_rows)==count
            successes=sum(r['success'] for r in group_rows)
            rates.append(dict(arm=arm,label=LABELS[arm],group=group,successes=successes,trials=count,success_rate=successes/count))
            if arm!='common_v184_10000':
                contrasts[group][arm]=dict(**paired(selected,'common_v184_10000',arm),
                    task_cluster_95pp=cluster_interval(selected,'common_v184_10000',arm))
    out=HERE/(('final_' if final else 'historical_')+'CPU_'+os.environ['SLURM_JOB_ID']);out.mkdir()
    (out/'source_at_execution.py').write_bytes(Path(__file__).read_bytes())
    for name,records in [('success_rates.csv',rates),('all_fixed_cases.csv',rows)]:
        with (out/name).open('x',newline='') as handle:
            fields=list(records[0]);writer=csv.DictWriter(handle,fieldnames=fields,extrasaction='ignore')
            writer.writeheader();writer.writerows(records)
    summary=dict(status='completed',CPU_job=os.environ['SLURM_JOB_ID'],includes_new_results=final,
        plan=plan['identity_sha256'],metrics=rates,descriptive_contrasts_to_common=contrasts,
        inputs=inputs,rows=rows,new_rollouts=0,new_training_updates=0,GPU_calls=0,Shared_writes=0,
        scope=plan['comparison'])
    write(out/'summary.json',summary)
    lines=['# 共同初始化上下文：不能将恢复旧表现称为新的视觉对齐收益','',
        '共同v18410k含已有clean腕部定位监督；不是原始发布C0。所有续训设置继承同一起点。',
        '共同10k没有本轮额外5000更新，因此与15k的差别是描述性上下文；主要匹配因果比较仍是两个同样固定参考的新组。',
        '这些是seed0已暴露LIBERO10/Long Plus视觉开发案例，不能用于未见测试或普遍显著性声明。',
        '', '| 设置 | Clean | OOD | 光照 | 背景 | 传感器 |','|---|---|---|---|---|---|']
    for arm in expected_arms:
        values=[next(r for r in rates if r['arm']==arm and r['group']==g) for g in GROUPS]
        lines.append('|'+LABELS[arm]+'|'+'|'.join(f"{r['success_rate']*100:.1f}% ({r['successes']}/{r['trials']})" for r in values)+'|')
    lines+=['','逐例配对和描述性任务聚类区间保留于summary.json；不据此挑选checkpoint或改动已锁主报告。',
        '只有同时相对匹配对照改善、并超过共同起点，才可能提供进一步扩大验证的依据；仍不自动代表新的正式OOD泛化证据。']
    (out/'findings.md').write_text('\n'.join(lines)+'\n')
    write(HERE/('FINAL.json' if final else 'HISTORICAL.json'),dict(status='completed',CPU_job=os.environ['SLURM_JOB_ID'],summary=str(out/'summary.json'),report=str(out/'findings.md'),sha256=sha(out/'summary.json')))
    print('INITIALIZATION_CONTEXT_COMPLETE',out,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=('prepare','historical','final'));args=parser.parse_args()
    if args.stage=='prepare':prepare()
    else:main(args.stage=='final')
