"""Join verified development outcomes to the measured cost of each policy forward."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ALIGN = HERE.parent
PARENT = ALIGN/'v184_query_free_wrist_policy/development/verified_paired_10k_clean20_plus120.json'
GROUPS = ('Clean','OOD','Light Conditions','Background Textures','Sensor Noise')


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def table(path, rows):
    with path.open('x',newline='') as stream:
        writer=csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def deployment_cost(row, sources):
    meta=Path(row['metadata'])
    assert sha(meta)==row['metadata_sha256']
    m=read(meta)
    assert m['case_id']==row['case_id'] and m['status']=='completed'
    assert m['steps']==row['steps'] and m['success']==row['success'] and m['checkpoint_sha256']==row['checkpoint_sha256']
    timing=meta.with_name('policy_timing.json')
    memory=meta.with_name('policy_memory.json')
    t,mem=read(timing),read(memory)
    assert t['online_teacher'] is False and mem['teacher_in_inference'] is False and mem['reference_in_inference'] is False
    assert mem['checkpoint_sha256']==row['checkpoint_sha256'] and mem['GPU_job']==m['GPU_job']
    seconds=t['seconds']
    assert len(seconds)==row['action_chunks']==(row['steps']+7)//8
    assert all(np.isfinite(s) and s>0 for s in seconds)
    for f in (meta,timing,memory):
        sources[str(f)]=sha(f)
    allocated,reserved=mem['peak_torch_allocated_bytes'],mem['peak_torch_reserved_bytes']
    assert 0<allocated<=reserved
    return seconds,dict(arm=row['arm'],case_id=row['case_id'],category=row['category'],GPU_job=mem['GPU_job'],
        GPU=mem['GPU'],steps=row['steps'],replans=len(seconds),synchronized_policy_seconds=sum(seconds),
        trial_median_ms=float(np.median(seconds)*1000),peak_allocated_bytes=allocated,peak_reserved_bytes=reserved)


def main(historical):
    lock=read(HERE/'research_manifest.json')['existing_fixed_experiment']
    history=read(PARENT)
    assert history['checkpoints']['candidate']==lock['common_initialization']['receipt']['sha256']
    anchor={r['case_id']:r for r in history['rows']}
    assert len(anchor)==len(history['rows'])==140
    sources={str(PARENT):sha(PARENT)}
    if historical:
        base=ALIGN/'policy_reference_alignment'
        arms=('reference_control','reference_and_KV')
        pointer=read(base/'reports/LATEST.json')
    else:
        base=ALIGN/'teacher_mean_alignment'
        arms=tuple(lock['arms'])
        pointer=read(base/'LATEST.json')
    report_path=Path(pointer['path'])
    assert sha(report_path)==pointer['sha256']
    report=read(report_path)
    assert report['status']=='completed' and report['new_rollouts']==len(arms)*140
    sources[str(report_path)]=sha(report_path)
    # The older reference study and the ongoing three-arm study have different report schemas.
    input_hashes=report['inputs'] if historical else report['proof_sources']
    raw,groups,speed=[],[],[]
    for arm in arms:
        path=base/'evaluations'/arm/'development/summary.json'
        assert input_hashes[str(path)]==sha(path)
        sources[str(path)]=sha(path)
        rows=[r for r in read(path)['rows'] if r['arm']==arm]
        assert len(rows)==140 and {r['case_id'] for r in rows}==anchor.keys()
        latencies=[]
        costs=[]
        for r in rows:
            a=anchor[r['case_id']]
            assert r['protocol_sha256']==lock['locked_development_protocol']
            assert all(a[k]==r[k] for k in ('case_id','task_index','category','suite','perturbation','policy_seed','init_state_id','protocol_sha256'))
            samples,cost=deployment_cost(r,sources)
            latencies.extend(samples)
            costs.append(cost)
        raw.extend(costs)
        ms=1000*np.asarray(latencies)
        speed.append(dict(arm=arm,trials=len(costs),replans=len(ms),neural_ms_p50=float(np.median(ms)),
            neural_ms_p95=float(np.quantile(ms,.95)),mean_of_trial_medians_ms=float(np.mean([c['trial_median_ms'] for c in costs])),
            peak_allocated_GiB=max(c['peak_allocated_bytes'] for c in costs)/2**30,
            peak_reserved_GiB=max(c['peak_reserved_bytes'] for c in costs)/2**30,online_teacher_calls=0))
        rates={}
        for g in GROUPS:
            subset=[r for r in rows if r['category']==g or (g=='OOD' and r['suite']=='plus')]
            n=len(subset)
            assert n==({'Clean':20,'OOD':120}.get(g,40))
            wins=sum(r['success'] and not anchor[r['case_id']]['candidate'] for r in subset)
            losses=sum(not r['success'] and anchor[r['case_id']]['candidate'] for r in subset)
            new=sum(r['success'] for r in subset)
            prior=sum(anchor[r['case_id']]['candidate'] for r in subset)
            assert new-prior==wins-losses
            rates[g]=100*new/n
            groups.append(dict(arm=arm,group=g,trials=n,successes=new,initialization_successes=prior,
                wins_vs_initialization=wins,losses_vs_initialization=losses,percentage_point_change=100*(wins-losses)/n))
        speed[-1]['clean_minus_OOD_pp']=rates['Clean']-rates['OOD']
    name='historical' if historical else 'matched20k'
    out=HERE/f'deployment_{name}_CPU_{os.environ["SLURM_JOB_ID"]}'
    out.mkdir(exist_ok=False)
    table(out/'inference_cost.csv',speed)
    table(out/'trials.csv',raw)
    table(out/'common_initialization_comparison.csv',groups)
    (out/'source_hashes.json').write_text(json.dumps(sources,indent=2)+'\n')
    notes=['# 开发评测的控制差距与部署成本','',
        '| 策略 | Clean | OOD | Clean−OOD | OOD 相对共同起点 | 每次 8 步重规划 P50 / P95 | 策略显存峰值 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for s in speed:
        rs={r['group']:r for r in groups if r['arm']==s['arm']}
        clean,ood=rs['Clean'],rs['OOD']
        notes.append(f"| {s['arm']} | {clean['successes']}/20 | {ood['successes']}/120 | {s['clean_minus_OOD_pp']:.1f} pp | "
            f"{ood['percentage_point_change']:+.1f} pp | {s['neural_ms_p50']:.1f} / {s['neural_ms_p95']:.1f} ms | {s['peak_allocated_GiB']:.2f} GiB |")
    notes+=['','共同 v184 起点的训练预算较少，相对它的变化是描述性对照。新对齐目标的效果须比较同预算独立训练的分支。'
        '本表来自已曝光的十任务开发子集，包含光照、背景和传感器扰动。每个策略的 140 条轨迹使用相同初始化清单。',
        '', 'P50/P95 由全部实际策略重规划耗时合并计算，长轨迹有更高权重。CSV 另列每例等权的中位数均值。'
        '计时涵盖同步的神经网络动作生成，显存是策略进程的 PyTorch 峰值。模拟器渲染、驱动和端到端环境耗时单独计量。教师与固定参考在部署时移除。',
        '', '[逐例原始汇总](trials.csv) · [各类成功数及输赢](common_initialization_comparison.csv) · [耗时与显存](inference_cost.csv)']
    (out/'findings.md').write_text('\n'.join(notes)+'\n')
    print(out,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--historical',action='store_true')
    main(p.parse_args().historical)
