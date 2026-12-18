"""All40 Theia outcomes paired to the matched original full-head control."""
import csv
import json
import os
from pathlib import Path
import subprocess

import numpy as np
os.environ.setdefault('MPLCONFIGDIR','/tmp/researcher_v38_matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from v33.common import digest, now, sha, write
from v34 import safe_storage
from v37.evaluate import validate_result as validate_control
from .evaluate import BASE, ASSETS, load_plan, validate_result

GROUPS = ['Clean','Light Conditions','Background Textures','Sensor Noise','OOD']


def save_csv(path,rows):
    with path.open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def main():
    assert not (BASE/'evaluation_completion.json').exists()
    plan=load_plan()
    jobs=json.loads((BASE/'evaluation_jobs.json').read_text());assert len(jobs)==4
    ids={str(j) for j in jobs.values()}
    raw=subprocess.check_output(['sacct','-j',','.join(sorted(ids)),'-n','-P','--format=JobIDRaw,State,ExitCode,ElapsedRaw'],text=True,timeout=45)
    states={p[0]:dict(state=p[1],exit_code=p[2],seconds=int(p[3])) for line in raw.splitlines() if (p:=line.split('|'))[0] in ids}
    assert set(states)==ids and all(s['state']=='COMPLETED' and s['exit_code']=='0:0' for s in states.values())
    completion=json.loads(Path(plan['reference_completion']).read_text())
    assert completion['status']=='completed' and completion['new_valid_rollouts']==40
    assert sha(completion['summary'])==completion['summary_sha256']
    control_summary=json.loads(Path(completion['summary']).read_text())
    assert control_summary['status']=='completed'
    control_plan=json.loads(Path(plan['reference_plan']).read_text())
    assert control_plan['identity_sha256']==plan['reference_plan_sha256']
    assert control_plan['identity_sha256']==digest({k:v for k,v in control_plan.items() if k!='identity_sha256'})
    assert control_plan['cases']==plan['cases']
    rows,evidence,latencies,peaks=[],{},[],[]
    cases={c['case_id']:c for c in plan['cases']}
    model=dict(arm='full_head_theia',**plan['models']['full_head_theia'])
    seen=set()
    for shard in range(4):
        path=BASE/'evaluation/full_head_theia'/f'shard{shard}/status.json'
        status=json.loads(path.read_text())
        assert status['status']=='completed' and status['completed_trials']==10
        assert status['plan_sha256']==plan['identity_sha256'] and status['checkpoint_sha256']==model['sha256']
        assert str(status['job_id'])==str(jobs[f'full_head_theia_shard{shard}'])
        evidence[str(path)]=sha(path);peaks.append(status['peak_torch_allocated_bytes'])
        for record in status['results']:
            case_id=record['case_id'];assert case_id not in seen;seen.add(case_id)
            metadata=Path(record['metadata']);actual=json.loads(metadata.read_text());case=cases[case_id]
            validate_result(metadata.parent,actual,case,model,plan)
            assert actual['v38_completed'] and actual['checkpoint_sha256']==model['sha256']
            video=metadata.parent/'simulator_rollout.mp4';assert video.is_file() and video.stat().st_size>0
            rows.append(dict(arm='full_head_theia',case_id=case_id,task_index=case['task_index'],category=case['category'],
                success=int(actual['success']),steps=actual['steps'],metadata=str(metadata),video=str(video),
                checkpoint_sha256=model['sha256'],source='new v38 fixed20k exposed development'))
            evidence[str(metadata)]=sha(metadata)
            timing=metadata.parent/'policy_timing.json'
            if timing.exists():
                measured=json.loads(timing.read_text());assert len(measured['seconds'])==(actual['steps']+7)//8
                latencies.extend(measured['seconds']);evidence[str(timing)]=sha(timing)
    assert seen==set(cases) and len(rows)==40
    candidate_paths={r['case_id']:Path(r['metadata']) for r in rows}
    reference_model=dict(arm='scratch_baseline',**plan['reference_model'])
    for case in plan['cases']:
        reference=plan['reference'][case['case_id']];metadata=Path(reference['metadata'])
        actual=json.loads(metadata.read_text())
        assert actual['v37_completed'] and actual['status']=='completed'
        assert actual['checkpoint_sha256']==reference['checkpoint_sha256']==reference_model['sha256']
        assert control_summary['evidence_sha256'][str(metadata)]==sha(metadata)
        validate_control(metadata.parent,actual,case,reference_model,control_plan)
        first=json.loads((candidate_paths[case['case_id']].parent/'canonical_start_guard.json').read_text())
        second=json.loads((metadata.parent/'canonical_start_guard.json').read_text())
        assert first['actual']==second['actual'],('Unpaired initial physics/RGB',case['case_id'])
        video=metadata.parent/'simulator_rollout.mp4';assert video.is_file() and video.stat().st_size>0
        rows.append(dict(arm='scratch_baseline',case_id=case['case_id'],task_index=case['task_index'],category=case['category'],
            success=int(actual['success']),steps=actual['steps'],metadata=str(metadata),video=str(video),
            checkpoint_sha256=reference_model['sha256'],source='reused v37 matched full-random no-alignment20k'))
        evidence[str(metadata)]=sha(metadata)
    keyed={(r['arm'],r['case_id']):r for r in rows};rates,pairs=[],[]
    for group in GROUPS:
        selected=[c for c in plan['cases'] if (c['category']!='Clean' if group=='OOD' else c['category']==group)]
        for arm in ['scratch_baseline','full_head_theia']:
            wins=sum(keyed[arm,c['case_id']]['success'] for c in selected)
            rates.append(dict(arm=arm,category=group,successes=wins,trials=len(selected),success_percent=100*wins/len(selected)))
        wins=[c['case_id'] for c in selected if keyed['full_head_theia',c['case_id']]['success']>keyed['scratch_baseline',c['case_id']]['success']]
        losses=[c['case_id'] for c in selected if keyed['full_head_theia',c['case_id']]['success']<keyed['scratch_baseline',c['case_id']]['success']]
        pairs.append(dict(category=group,wins=len(wins),losses=len(losses),ties=len(selected)-len(wins)-len(losses),
            net_successes=len(wins)-len(losses),trials=len(selected),win_case_ids=wins,loss_case_ids=losses))
    safe_storage.BASE=BASE;safe_storage.storage_check(10_000_000)
    output=ASSETS/'results';output.mkdir(parents=True,exist_ok=False);(BASE/'results').symlink_to(output,target_is_directory=True)
    save_csv(output/'rollouts.csv',rows);save_csv(output/'success_rates.csv',rates);write(output/'paired_cases.json',pairs)
    figure,axes=plt.subplots(1,2,figsize=(6.5,3.5),layout='constrained')
    for axis,group in zip(axes,['Clean','OOD']):
        values=[next(r for r in rates if r['arm']==arm and r['category']==group) for arm in ['scratch_baseline','full_head_theia']]
        axis.bar([0,1],[r['success_percent'] for r in values],color=['#64748b','#2563eb'],width=.6)
        for index,row in enumerate(values):axis.text(index,row['success_percent']+2,f"{row['successes']}/{row['trials']}",ha='center')
        axis.set(ylim=(0,110),title=group,ylabel='Success (%)',xticks=[0,1],xticklabels=['No alignment','Theia H8'])
        axis.spines[['top','right']].set_visible(False)
    figure.suptitle('Matched full-random actor ·20k ·one seed ·exposed development',fontsize=9)
    for suffix in ['png','pdf']:figure.savefig(output/('success_rates.'+suffix),dpi=160)
    plt.close(figure)
    result=dict(status='completed',utc=now(),new_valid_rollouts=40,reused_reference_rollouts=40,total_table_rows=80,
        plan_sha256=plan['identity_sha256'],rates=rates,pairs=pairs,scheduler=states,evidence_sha256=evidence,
        reference_completion_sha256=sha(plan['reference_completion']),reference_summary_sha256=completion['summary_sha256'],
        allocated_new_evaluation_GPU_hours=sum(s['seconds'] for s in states.values())/3600,
        reused_reference_evaluation_GPU_hours=control_summary['allocated_new_evaluation_GPU_hours'],
        policy_latency=dict(median_chunk_seconds=float(np.median(latencies)) if latencies else None,
            p95_chunk_seconds=float(np.percentile(latencies,95)) if latencies else None,
            measured_chunks=len(latencies),peak_torch_allocated_bytes=max(peaks),
            scope='resident complete policy, no online teacher; real trajectories/hardware, not isolated same-state latency benchmark'),
        interpretation=plan['interpretation'],initial_physics_RGB_and_RNG_rule_paired=True,
        no_claim_of_same_states_after_policy_actions=True,no_full_or_unseen_benchmark_claim=True,
        no_automatic_new_training_or_hyperparameter_selection=True)
    write(output/'summary.json',result)
    write(BASE/'evaluation_completion.json',dict(status='completed',utc=now(),new_valid_rollouts=40,
        reused_reference_rollouts=40,summary=str(output/'summary.json'),summary_sha256=sha(output/'summary.json')))
    lines=['# 同架构完整随机动作头：Theia与无对齐20k闭环','',
        '40条Theia开发rollout全部完成，复用相同40案例的v37完整随机无对齐结果。两者相同C0/actor初始化、层、动作/视频目标、clean数据和更新预算；Theia额外教师/P仅在训练监督使用。','',
        '| 设置 | Clean | 光照 | 背景 | 传感器 | OOD |','|---|---|---|---|---|---|']
    for arm in ['scratch_baseline','full_head_theia']:
        values=[next(r for r in rates if r['arm']==arm and r['category']==g) for g in GROUPS]
        lines.append('| '+arm+' | '+' | '.join(f"{r['success_percent']:.1f}% ({r['successes']}/{r['trials']})" for r in values)+' |')
    lines+=['','一个seed、每任务/类别一个起点、已暴露LIBERO-10/Long视觉开发子集；不能据此确认普遍稳定或显著收益。起点物理/RGB及RNG规则逐案核对，执行后的状态自然分歧。真实失败保留，没有以成功率过滤案例或选checkpoint。',
        '', '[逐案例与录像](results/rollouts.csv) · [配对获益/退化](results/paired_cases.json) · [训练曲线](training_curves.md) · [实际成本和证据](results/summary.json)','']
    (BASE/'evaluation_findings.md').write_text('\n'.join(lines))
    print(json.dumps(dict(status='completed',new_valid_rollouts=40,rates=rates)),flush=True)


if __name__ == '__main__':
    main()
