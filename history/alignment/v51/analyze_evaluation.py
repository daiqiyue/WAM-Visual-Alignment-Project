"""All140 candidate outcomes paired with both existing same-budget warm controls."""
import csv
import json
import os
from pathlib import Path
import subprocess
import numpy as np
os.environ.setdefault('MPLCONFIGDIR','/tmp/researcher_v51_matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from v34 import safe_storage
from .common import BASE,now,sha,write
from .evaluate import ASSETS,load_plan,validate_result


def main():
    assert not (BASE/'evaluation_completion.json').exists()
    identity=load_plan();jobs=json.loads((BASE/'evaluation_jobs.json').read_text());assert len(jobs)==7
    ids={str(j) for j in jobs.values()}
    raw=subprocess.check_output(['sacct','-j',','.join(sorted(ids)),'-n','-P','--format=JobIDRaw,State,ExitCode,ElapsedRaw'],text=True,timeout=45)
    states={p[0]:dict(state=p[1],exit_code=p[2],seconds=int(p[3])) for line in raw.splitlines() if (p:=line.split('|'))[0] in ids}
    assert set(states)==ids and all(v['state']=='COMPLETED' and v['exit_code']=='0:0' for v in states.values())
    cases={c['case_id']:c for c in identity['cases']};model=dict(arm='dinov3',**identity['models']['dinov3'])
    rows,evidence,starts=[],{},{}
    for shard in range(7):
        path=BASE/'evaluation/dinov3'/f'shard{shard}/status.json';status=json.loads(path.read_text())
        assert status['status']=='completed' and status['completed_trials']==20 and status['plan_sha256']==identity['identity_sha256']
        assert str(status['job_id'])==str(jobs[f'dinov3_shard{shard}'])
        evidence[str(path)]=sha(path)
        for record in status['results']:
            case=cases[record['case_id']];metadata=Path(record['metadata']);result=json.loads(metadata.read_text())
            validate_result(metadata.parent,result,case,model,identity)
            assert result['v51_completed'] and result['checkpoint_sha256']==model['sha256']
            video=metadata.parent/'simulator_rollout.mp4';assert video.exists() and video.stat().st_size>0
            starts[case['case_id']]=json.loads((metadata.parent/'canonical_start_guard.json').read_text())['actual']
            rows.append(dict(arm='dinov3',case_id=case['case_id'],task_index=case['task_index'],category=case['category'],
                success=int(result['success']),steps=result['steps'],metadata=str(metadata),video=str(video),
                checkpoint_sha256=model['sha256'],source='new v51 dinov3-weighted, exposeddev'))
            evidence[str(metadata)]=sha(metadata)
    assert len(rows)==len(starts)==140
    for arm,references in identity['reference_pairs'].items():
        for case_id,reference in references.items():
            metadata=Path(reference['metadata']);assert sha(metadata)==reference['metadata_sha256']
            result=json.loads(metadata.read_text());assert result['status']=='completed' and result['v34_completed']
            assert result['checkpoint_sha256']==reference['checkpoint_sha256']
            guard=metadata.parent/'canonical_start_guard.json';assert sha(guard)==reference['guard_sha256']
            assert json.loads(guard.read_text())['actual']==starts[case_id]
            case=cases[case_id]
            rows.append(dict(arm=arm,case_id=case_id,task_index=case['task_index'],category=case['category'],
                success=int(result['success']),steps=result['steps'],metadata=str(metadata),video=reference['video'],
                checkpoint_sha256=reference['checkpoint_sha256'],source='reused v34 same-budget control'))
            evidence[str(metadata)]=sha(metadata)
    keyed={(r['arm'],r['case_id']):r for r in rows};assert len(keyed)==420
    rates,pairs=[],[];groups=['Clean','Light Conditions','Background Textures','Sensor Noise','OOD']
    for category in groups:
        selected=[c for c in identity['cases'] if (c['category']!='Clean' if category=='OOD' else c['category']==category)]
        for arm in ['baseline','patch','dinov3']:
            wins=sum(keyed[arm,c['case_id']]['success'] for c in selected)
            rates.append(dict(arm=arm,category=category,successes=wins,trials=len(selected),percent=100*wins/len(selected)))
        for arm in ['baseline','patch']:
            win=[c['case_id'] for c in selected if keyed['dinov3',c['case_id']]['success']>keyed[arm,c['case_id']]['success']]
            loss=[c['case_id'] for c in selected if keyed['dinov3',c['case_id']]['success']<keyed[arm,c['case_id']]['success']]
            pairs.append(dict(reference=arm,category=category,wins=len(win),losses=len(loss),net_successes=len(win)-len(loss),
                trials=len(selected),win_case_ids=win,loss_case_ids=loss))
    safe_storage.BASE=BASE;safe_storage.storage_check(10_000_000)
    output=ASSETS/'results';output.mkdir(parents=True,exist_ok=False);(BASE/'results').symlink_to(output,target_is_directory=True)
    for name,values in [('rollouts',rows),('success_rates',rates)]:
        with (output/(name+'.csv')).open('w') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(values[0]));writer.writeheader();writer.writerows(values)
    write(output/'paired_cases.json',pairs)
    figure,axes=plt.subplots(1,2,figsize=(8,3.5),layout='constrained')
    for axis,category in zip(axes,['Clean','OOD']):
        selected=[next(r for r in rates if r['arm']==arm and r['category']==category) for arm in ['baseline','patch','dinov3']]
        axis.bar(range(3),[r['percent'] for r in selected],color=['#64748b','#94a3b8','#2563eb'],width=.65)
        for i,row in enumerate(selected):axis.text(i,row['percent']+2,f"{row['successes']}/{row['trials']}",ha='center')
        axis.set(ylim=(0,110),xticks=range(3),xticklabels=['No alignment','Theia','DINOv3 patches'],title=category,ylabel='Success (%)')
        axis.spines[['top','right']].set_visible(False)
    figure.suptitle('Same warmhead /20k /one seed · exposed LIBERO10 visual development subset',fontsize=9)
    for ext in ['png','pdf']:figure.savefig(output/('success_rates.'+ext),dpi=160)
    plt.close(figure)
    value=dict(status='completed',utc=now(),new_valid_rollouts=140,reused_control_rollouts=280,rates=rates,pairs=pairs,
        evidence_sha256=evidence,plan_sha256=identity['identity_sha256'],scheduler=states,
        new_evaluation_GPU_hours=sum(v['seconds'] for v in states.values())/3600,
        initially_paired_physics_RGB_and_RNG_rule=True,trajectories_not_claimed_identical_after_actions=True,
        interpretation=identity['interpretation'],one_seed_exposed_subset_only=True,no_automatic_more_training=True)
    write(output/'summary.json',value)
    write(BASE/'evaluation_completion.json',dict(status='completed',utc=now(),new_valid_rollouts=140,reused_control_rollouts=280,
        summary=str(output/'summary.json'),summary_sha256=sha(output/'summary.json')))
    lines=['# DINOv3 patch教师：20k闭环结果','','| 方法 | Clean | 光照 | 背景 | 传感器 | OOD |','|---|---|---|---|---|---|']
    for arm in ['baseline','patch','dinov3']:
        selected=[next(r for r in rates if r['arm']==arm and r['category']==g) for g in groups]
        lines.append('| '+arm+' | '+' | '.join(f"{r['percent']:.1f}% ({r['successes']}/{r['trials']})" for r in selected)+' |')
    lines+=['','primary比较dinov3与同结构Theia；同时对比更强无对齐对照。保留全部净获益和损失。单seed/已暴露开发子集，不称完整benchmark或普遍显著收益。',
        '', '[逐案例及所有录像](results/rollouts.csv) · [配对得失](results/paired_cases.json) · [完整证据](results/summary.json)','']
    (BASE/'evaluation_findings.md').write_text('\n'.join(lines))


if __name__=='__main__':main()
