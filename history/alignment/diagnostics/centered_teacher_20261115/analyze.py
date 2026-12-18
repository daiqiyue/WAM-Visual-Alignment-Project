"""One fixed feature-centering operation on existing development teacher features.
No fitting, teacher execution, new rendering, training or policy rollout.
"""
from pathlib import Path
import collections
import csv
import hashlib
import json
import os
import statistics
import numpy as np
import torch
from torch.nn import functional as F
from v33.common import ROOT, digest, now, sha, write

BASE = Path(__file__).resolve().parent
SOURCE = ROOT / 'alignment/v43'


def main():
    torch.set_num_threads(2);assert not torch.cuda.is_initialized()
    plan = json.loads((SOURCE/'plan_v2.json').read_text())
    assert plan['identity_sha256'] == digest({k:v for k,v in plan.items() if k!='identity_sha256'})
    proof = json.loads((SOURCE/'revision_check_v2/result.json').read_text())
    assert proof['status']=='completed' and proof['plan_sha256']==plan['identity_sha256']
    original = list(csv.DictReader((SOURCE/'revision_check_v2/probe_results/measurements.csv').open()))
    original_index = {(r['pair_id'],int(r['RGB_offset']),r['camera']):r for r in original}
    features = SOURCE/'revision_check_v2/probe_results/features'
    assert not (BASE/'result.json').exists()
    cache={}; hashes={};rows=[]; max_reproduction_error=0.

    def encode_existing(rgb):
        key=hashlib.sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest()
        if key not in cache:
            p=features/(key+'.pt');value=torch.load(p,map_location='cpu',weights_only=False)
            assert value['RGB_sha256']==key
            assert value['teacher_identity']==proof['teacher_identity']
            assert value['role']=='evaluation only, never a training target cache'
            tensor=value['feature'].float()
            assert tensor.shape==(196,768) and torch.isfinite(tensor).all()
            cache[key]=tensor;hashes[str(p.resolve())]=sha(p)
        return cache[key]

    for item in plan['pairs']:
        p=ROOT/item['npz'];assert sha(p)==item['sha256']
        with np.load(p,allow_pickle=False) as arrays:
            clean=[[encode_existing(arrays['clean_rgb'][t,v]) for v in range(2)] for t in range(5)]
            ood=[[encode_existing(arrays['perturbed_rgb'][t,v]) for v in range(2)] for t in range(5)]
        for t,offset in enumerate([0,2,4,6,8]):
            for v,camera in enumerate(['external','wrist']):
                raw_a,raw_b=clean[t][v],ood[t][v]
                raw_cos=float(F.cosine_similarity(raw_a,raw_b,dim=-1,eps=1e-8).mean())
                previous=original_index[(item['pair_id'],offset,camera)]
                max_reproduction_error=max(max_reproduction_error,abs(raw_cos-float(previous['patch_cosine'])))
                raw_motion=(raw_a-clean[0][v]).norm()
                for operation in ['raw','per_image_spatial_center']:
                    transform=(lambda x:x) if operation=='raw' else (lambda x:x-x.mean(dim=0,keepdim=True))
                    a,b=transform(raw_a),transform(raw_b)
                    a0,b0=transform(clean[0][v]),transform(ood[0][v])
                    delta=a-a0;delta_error=(b-b0)-delta
                    absolute=(b-a).norm()
                    r=dict(pair_id=item['pair_id'],task_index=item['task_index'],category=item['category'],RGB_offset=offset,
                        camera=camera,operation=operation,patch_cosine=float(F.cosine_similarity(a,b,dim=-1,eps=1e-8).mean()),
                        absolute_error_norm=float(absolute),absolute_relative_L2=float(absolute/a.norm().clamp_min(1e-8)),
                        feature_norm_retention=float(a.norm()/raw_a.norm().clamp_min(1e-8)),
                        delta_metrics_available=bool(raw_motion>1e-8))
                    if raw_motion>1e-8:
                        r.update(clean_temporal_norm_retention=float(delta.norm()/raw_motion),
                            absolute_error_over_common_raw_clean_change=float(absolute/raw_motion),
                            absolute_error_over_own_clean_change=float(absolute/delta.norm().clamp_min(1e-8)),
                            delta_error_over_common_raw_clean_change=float(delta_error.norm()/raw_motion),
                            delta_error_over_own_clean_change=float(delta_error.norm()/delta.norm().clamp_min(1e-8)))
                    rows.append(r)
    assert len(rows)==600 and len(cache)==350 and max_reproduction_error<1e-6
    columns=list(dict.fromkeys(k for row in rows for k in row))
    with (BASE/'measurements.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader();writer.writerows(rows)
    metrics=['patch_cosine','absolute_relative_L2','feature_norm_retention','clean_temporal_norm_retention',
        'absolute_error_over_common_raw_clean_change','absolute_error_over_own_clean_change',
        'delta_error_over_common_raw_clean_change','delta_error_over_own_clean_change']
    summaries=[]
    for category in sorted({r['category'] for r in rows}):
        for camera in ['both','external','wrist']:
            for operation in ['raw','per_image_spatial_center']:
                subset=[r for r in rows if r['category']==category and r['operation']==operation and (camera=='both' or r['camera']==camera)]
                summary=dict(category=category,camera=camera,operation=operation,rows=len(subset),independent_tasks=10)
                for metric in metrics:
                    per_task=collections.defaultdict(list)
                    for r in subset:
                        if metric in r:per_task[r['task_index']].append(r[metric])
                    summary[metric]=statistics.mean(statistics.mean(values) for values in per_task.values())
                summaries.append(summary)
    result=dict(status='completed_CPU_diagnostic_only',utc=now(),CPU_job=os.environ['SLURM_JOB_ID'],
        source_plan_sha256=plan['identity_sha256'],source_result_sha256=sha(SOURCE/'revision_check_v2/result.json'),
        source_features_sha256=hashes,source_script_sha256=sha(__file__),raw_cosine_reproduction_max_abs_error=max_reproduction_error,
        measured_rows=600,paired_sources=30,independent_tasks=10,unique_existing_features=350,summaries=summaries,
        operation='Subtract each image own mean across196spatialpatches; no learned parameters or parameter sweep.',
        role='Existing exposed Long visual development diagnosis only. All OOD features remain isolated from training caches.',
        new_training_updates=0,new_teacher_encodings=0,new_GPU_compute=0,new_rendering=0,new_policy_rollouts=0,
        control_success=None,interpretation='Lower feature mismatch alone does not establish information preservation, student learnability or OOD control benefit. Own/common clean-change denominators and retained temporal energy are reported. Sensor wrist is unchanged and cannot demonstrate robustness.')
    write(BASE/'result.json',result)
    lines=['# 固定空间去均值：已有Theia特征的CPU诊断','',
        '只复用v43的30对同状态clean/OOD、350个已有特征。固定操作为每张图减去196个patch的空间均值，不拟合参数、不扫配置。原始cosine逐项复现，OOD特征不进入训练。','',
        '| 扰动 | 表示 | patch cosine | 绝对误差/自身clean时间变化 | clean时间变化保留比例 |',
        '|---|---|---:|---:|---:|']
    for r in summaries:
        if r['camera']=='both':lines.append(f"|{r['category']}|{r['operation']}|{r['patch_cosine']:.4f}|{r['absolute_error_over_own_clean_change']:.4f}|{r['clean_temporal_norm_retention']:.4f}|")
    lines+=['','去均值也会改变特征内容和范数，不能仅凭绝对误差减少就说更鲁棒；因此同时报告各自/共同原始时间变化分母和保留能量。外部/腕部所有拆分和原始600行均保存。传感器案例腕部RGB未变，不能据此声称抗噪。','',
        '本次0GPU、0教师编码、0训练、0新rollout。不自动准入新方法；先结合真实结果判断这一个操作是否提供下一项训练的依据。','',
        '[完整结果](result.json) · [全部原始配对行](measurements.csv)']
    (BASE/'findings.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'status':result['status'],'rows':len(rows),'raw_reproduction_error':max_reproduction_error,'summaries':[r for r in summaries if r['camera']=='both']},indent=2))
    assert not torch.cuda.is_initialized()

if __name__=='__main__':main()
