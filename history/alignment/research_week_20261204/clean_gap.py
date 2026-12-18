"""Compare clean and perturbed trials at the same nominal task and init index."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent / 'teacher_mean_alignment'
CATEGORIES = ('Light Conditions', 'Background Textures', 'Sensor Noise')


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def analyzed_arm(rows, contract, sampled_tasks):
    assert len(rows) == 140 and {r['case_id'] for r in rows} == set(contract['cases'])
    groups = defaultdict(list)
    for r in rows:
        assert r['protocol_sha256'] == contract['protocol'] and r['success'] in (0, 1)
        assert r['steps'] > 0 and r['init_state_id'] in (7,8)
        assert r['case_id'].endswith(f"_i{r['init_state_id']:02}")
        groups[r['task_index'], r['init_state_id']].append(r)
    assert set(groups) == {(task, start) for task in range(10) for start in (7,8)}
    starts = []
    for (task, start), group in sorted(groups.items()):
        clean, = [r for r in group if r['suite']=='clean' and r['category']=='Clean']
        plus = [r for r in group if r['suite']=='plus']
        assert len(group)==7 and Counter(r['category'] for r in plus)=={name:2 for name in CATEGORIES}
        assert len({r['perturbation'] for r in plus})==6 and len({r['policy_seed'] for r in group})==1
        successes = sum(r['success'] for r in plus)
        starts.append(dict(arm=clean['arm'], task=task, init_index=start, policy_seed=clean['policy_seed'],
            clean_case=clean['case_id'], clean_success=int(clean['success']), plus_successes=successes,
            clean_and_all_six=int(clean['success']==1 and successes==6),
            plus_success_case_ids=' '.join(sorted(r['case_id'] for r in plus if r['success'])),
            plus_failed_case_ids=' '.join(sorted(r['case_id'] for r in plus if not r['success']))))
    clean_count=sum(r['clean_success'] for r in starts)
    plus_count=sum(r['plus_successes'] for r in starts)
    numerators=[sum(6*r['clean_success']-r['plus_successes'] for r in starts if r['task']==task) for task in range(10)]
    assert sum(numerators)==6*clean_count-plus_count
    task_gaps=np.array(numerators)*100/12
    draws=task_gaps[sampled_tasks].mean(axis=1)
    return starts,dict(clean=clean_count,plus=plus_count,clean_minus_plus_pp=sum(numerators)*100/120,
        task_bootstrap_gap_pp=np.quantile(draws,[.025,.975]).tolist(),clean_and_all_six=sum(r['clean_and_all_six'] for r in starts),
        successful_variants_per_start_histogram=[sum(r['plus_successes']==n for r in starts) for n in range(7)])


def main(historical):
    lock=read(HERE/'research_manifest.json')
    contract=read(STUDY/'training_plans/mean_none.json')['development']
    assert contract['protocol']==lock['existing_fixed_experiment']['locked_development_protocol']
    evidence={}
    if historical:
        src=HERE.parent/'native_kv_alignment_followup/development/summary.json'
        data=read(src)
        assert all(sha(p)==s for p,s in data['proof_sources'].items())
        rows=data['rows']
        expected={(arm,g):n for g in ('Clean','OOD') for arm,n in data['metrics'][g]['successes'].items()}
        evidence[str(src)]=sha(src)
        pairs=[('contact_native_15k','joint_current_kv')]
    else:
        ptr=read(STUDY/'LATEST.json')
        assert sha(ptr['path'])==ptr['sha256']
        report=read(ptr['path'])
        assert report['status']=='completed' and report['new_rollouts']==420
        evidence[ptr['path']]=ptr['sha256']
        rows=[]
        for arm in ('mean_none','mean_task','mean_teacher'):
            src=STUDY/'evaluations'/arm/'development/summary.json'
            assert sha(src)==report['proof_sources'][str(src)]
            data=read(src)
            assert data['arm']==arm and data['new_rollouts']==140 and all(r['arm']==arm for r in data['rows'])
            rows.extend(data['rows'])
            evidence[str(src)]=sha(src)
        expected={(r['arm'],r['group']):r['successes'] for r in report['metrics']}
        pairs=[('mean_none','mean_teacher'),('mean_task','mean_teacher'),('mean_none','mean_task')]
    arms=sorted({a for pair in pairs for a in pair})
    assert len(rows)==140*len(arms)
    task_draws=np.random.default_rng(20261119).integers(0,10,(10000,10))
    all_starts=[]; results={}
    for arm in arms:
        starts,res=analyzed_arm([r for r in rows if r['arm']==arm],contract,task_draws)
        assert (res['clean'],res['plus'])==(expected[arm,'Clean'],expected[arm,'OOD'])
        all_starts.extend(starts);results[arm]=res
    thresholds=lock['practical_success_criteria_for_future_locked_comparison']
    comparisons=[]
    for control,candidate in pairs:
        base=results[control];new=results[candidate]
        change=new['plus']-base['plus']
        gap=6*new['clean']-new['plus']
        loss=base['clean']-new['clean']
        comparisons.append(dict(control=control,candidate=candidate,
            plus_gain_cases=change,plus_gain_pp=100*change/120,clean_drop_pp=100*loss/20,
            meets_plus_gain=100*change>=120*thresholds['OOD_improvement_pp_over_matched_control'],
            within_clean_gap=100*abs(gap)<=120*thresholds['OOD_clean_gap_pp_max'],
            meets_clean_retention=100*loss<=20*thresholds['clean_drop_pp_max']))
    tag='historical' if historical else 'final'
    out=HERE/f'clean_gap_{tag}_CPU_{os.environ["SLURM_JOB_ID"]}'
    out.mkdir()
    with (out/'starts.csv').open('x',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(all_starts[0]));w.writeheader();w.writerows(all_starts)
    with (out/'summary.json').open('x') as stream:
        json.dump(dict(sources=evidence,threshold_source=sha(HERE/'research_manifest.json'),results=results,
            comparisons=comparisons,protocol=contract['protocol'],scope='Paired by task and nominal init index. '
            'The six Plus variants are fixed. The clean-to-Plus task gap interval resamples ten tasks jointly, '
            'conditional on one training seed. Original 20 starts, 120 perturbed trials per arm. No new rollouts.'),stream,indent=2)
    lines=['# Clean 与扰动环境的成功率差距','','| 策略 | Clean | OOD | 差距（百分点） | 按任务重采样的 95% 区间 | Clean 和六种扰动全部成功的开局 |',
           '|---|---:|---:|---:|---:|---:|']
    for arm,v in results.items():
        lo,hi=v['task_bootstrap_gap_pp']
        lines.append(f"| {arm} | {v['clean']}/20 | {v['plus']}/120 | {v['clean_minus_plus_pp']:.2f} | [{lo:.2f}, {hi:.2f}] | {v['clean_and_all_six']}/20 |")
    lines+=['','同一任务、同一初始状态编号下，各有一次 clean 和六次扰动评测。场景改变后，物理状态和操作轨迹可能不同。每个开局只计一次；重采样以任务为单位，同时保留该任务的 clean 和 OOD 记录。区间描述本次训练 seed 下的任务间差异。','',
            '[逐开局结果](starts.csv) · [预定阈值的逐项核对](summary.json)']
    (out/'findings.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--historical',action='store_true')
    main(ap.parse_args().historical)
