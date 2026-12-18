"""All-pair affine/shape depth diagnosis; read-only caches, no teacher or policy."""
import collections
import csv
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import torch
from v33.common import ROOT, now, digest, sha, write

BASE = Path(__file__).resolve().parent

def normalize(sequence):
    # One common scalar mean/std across both frames: no separate-frame erasure.
    mean = sequence.mean()
    std = sequence.std(ddof=0)
    assert std > 1e-8
    return (sequence - mean) / std

def components(x, y):
    mx, my = x.mean(), y.mean()
    sx, sy = x.std(ddof=0), y.std(ddof=0)
    assert min(sx, sy) > 1e-8
    r = np.mean((x-mx)*(y-my)) / (sx*sy)
    total = np.mean((y-x)**2)
    offset = (my-mx)**2
    contrast = (sy-sx)**2
    shape = 2*sx*sy*(1-r)
    assert np.isclose(total, offset+contrast+shape, rtol=1e-7, atol=1e-12)
    return dict(raw_MSE=float(total), offset_MSE=float(offset),
        contrast_MSE=float(contrast), shape_MSE=float(shape), correlation=float(r))

def regression():
    x=np.arange(196,dtype=np.float64).reshape(14,14)/196
    identity=components(x,x)
    assert identity['raw_MSE']==0
    offset=components(x,x+3)
    assert np.isclose(offset['offset_MSE'],9) and abs(offset['contrast_MSE'])<1e-20
    contrast=components(x,2*x-x.mean())
    assert contrast['offset_MSE']<1e-20 and abs(contrast['shape_MSE'])<1e-12
    s=np.stack([x,x+.05]); t=2*s+4
    assert np.allclose(normalize(s),normalize(t),atol=1e-12)
    assert np.linalg.norm(normalize(s)[1]-normalize(s)[0])>0
    return dict(identity=True,known_offset=True,known_contrast=True,
        common_positive_affine_invariance=True,within_sequence_temporal_change_retained=True)

def main():
    assert os.environ.get('SLURM_JOB_ID') and not os.environ.get('CUDA_VISIBLE_DEVICES','')
    torch.set_num_threads(1)
    plan=json.loads((BASE/'plan.json').read_text())
    assert plan['identity_sha256']==digest({k:v for k,v in plan.items() if k!='identity_sha256'})
    assert sha(__file__)==plan['source_sha256']
    proofpath=ROOT/plan['completion']
    assert sha(proofpath)==plan['completion_sha256']
    proof=json.loads(proofpath.read_text()); source=Path(proof['summary'])
    assert proof['status']=='completed' and sha(source)==proof['summary_sha256']==plan['summary_sha256']
    data=json.loads(source.read_text())
    pairs=json.loads((ROOT/plan['source_pair_plan']).read_text())['pairs']
    sequence_cache={}; rows=[]; regress=regression()
    def get(rgb):
        key=hashlib.sha256(np.stack(rgb).tobytes()).hexdigest()
        if key not in sequence_cache:
            item=data['sequences'][key]; path=Path(item['path']);assert sha(path)==item['sha256']
            value=torch.load(path,map_location='cpu',weights_only=False)
            assert value['role']=='exposeddevelopment_depth_diagnosis_only_never_training_target'
            assert value['input_RGB_sequence_sha256']==key
            array=value['pooled_log_depth'].numpy().astype(np.float64)
            assert array.shape==(2,14,14) and np.isfinite(array).all()
            sequence_cache[key]=array
        return sequence_cache[key]
    for pair in pairs:
        path=ROOT/pair['npz'];assert sha(path)==pair['sha256']
        with np.load(path,allow_pickle=False) as f:
            clean=f['clean_rgb'][[0,1]].copy();ood=f['perturbed_rgb'][[0,1]].copy()
        for view,camera in enumerate(['external','wrist']):
            a=get([clean[t,view] for t in range(2)])
            b=get([ood[t,view] for t in range(2)])
            za,zb=normalize(a),normalize(b)
            delta_raw=a[1]-a[0];delta_shape=za[1]-za[0]
            nr=np.linalg.norm(delta_raw);ns=np.linalg.norm(delta_shape)
            assert min(nr,ns)>1e-8
            for t,offset in enumerate([0,2]):
                row=dict(pair_id=pair['pair_id'],task_index=pair['task_index'],
                    category=pair['category'],camera=camera,RGB_offset=offset)
                row.update(components(a[t],b[t]))
                row.update(joint_sequence_standardized_MSE=float(np.mean((zb[t]-za[t])**2)),
                    raw_OOD_over_clean_change=float(np.linalg.norm(b[t]-a[t])/nr),
                    standardized_OOD_over_clean_change=float(np.linalg.norm(zb[t]-za[t])/ns),
                    raw_clean_repeat_current_MSE=float(np.mean(delta_raw**2)),
                    standardized_clean_repeat_current_MSE=float(np.mean(delta_shape**2)))
                if t==1:
                    row['raw_dynamic_error_over_clean_change']=float(np.linalg.norm((b[1]-b[0])-delta_raw)/nr)
                    row['standardized_dynamic_error_over_clean_change']=float(np.linalg.norm((zb[1]-zb[0])-delta_shape)/ns)
                rows.append(row)
    assert len(rows)==120 and len(sequence_cache)==70
    summaries=[]
    metrics=[k for k in rows[-1] if k not in ['pair_id','task_index','category','camera','RGB_offset']]
    for category in sorted({r['category'] for r in rows}):
        for camera in ['both','external','wrist']:
            selected=[r for r in rows if r['category']==category and (camera=='both' or r['camera']==camera)]
            out=dict(category=category,camera=camera,rows=len(selected),independent_tasks=10)
            for key in metrics:
                bytask=collections.defaultdict(list)
                for row in selected:
                    if key in row:bytask[row['task_index']].append(row[key])
                out[key]=float(np.mean([np.mean(v) for v in bytask.values()]))
            denominator=sum(r['raw_MSE'] for r in selected)
            for key in ['offset_MSE','contrast_MSE','shape_MSE']:
                out[key+'_fraction_of_aggregate_error']=(sum(r[key] for r in selected)/denominator if denominator>1e-15 else None)
            summaries.append(out)
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (BASE/'measurements.csv').open('x') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    result=dict(status='completed',utc=now(),CPU_job=os.environ['SLURM_JOB_ID'],
        plan_sha256=plan['identity_sha256'],source_summary_sha256=proof['summary_sha256'],
        regression=regress,summaries=summaries,rows=120,unique_sequences=70,
        new_GPU_compute=0,new_policy_rollouts=0,new_training_updates=0,
        scope=plan['limitations'],teacher_or_policy_loaded=False)
    assert not (BASE/'result.json').exists();write(BASE/'result.json',result)
    lines=['# 深度误差的偏移、对比度和空间结构分解','',
        '在查看本次分解数值前固定全部120行、两种表示和指标；这是旧开发数据驱动的探索性分析，不是新的未见测试。无教师重新编码、无策略训练、无新rollout。', '',
        '| 类别/相机 | 偏移占比 | 对比度占比 | 结构占比 | 原误差/clean变化 | 联合标准化后 |',
        '|---|---:|---:|---:|---:|---:|']
    for r in summaries:
        parts=[r[k+'_fraction_of_aggregate_error'] for k in ['offset_MSE','contrast_MSE','shape_MSE']]
        values=['unavailable' if v is None else f'{100*v:.1f}%' for v in parts]
        lines.append('|'+r['category']+'/'+r['camera']+'|'+'|'.join(values)+
            f"|{r['raw_OOD_over_clean_change']:.3f}|{r['standardized_OOD_over_clean_change']:.3f}|")
    lines += ['',
        'MSE精确分解：均值差² + 标准差差² + 2σcleanσood(1−相关)。占比按该组总MSE分解，不对接近零的逐样本比例取均值。传感器腕部输入完全相同，零误差时占比unavailable。', '',
        '联合标准化是每个双帧序列共用一个均值与标准差，分别处理clean和OOD；不使用配对目标拟合变换，不逐帧抹去时间变化。它会丢失整体深度对比，不能假设对控制无害。短间隔clean变化可能很小，比值不能解释为控制风险倍数。', '',
        '只证明已有预测图之间的统计关系，没有真实深度准确性、训练目标可学性或控制收益证据。保留全部类别和视角，不据有利点挑任务或改既定50k训练。', '',
        '[所有真实点](measurements.csv) · [精确结果](result.json) · [固定分析定义](plan.json)', '']
    (BASE/'findings.md').write_text('\n'.join(lines))
    write(BASE/'completed.json',dict(status='completed',utc=now(),CPU_job=os.environ['SLURM_JOB_ID'],result_sha256=sha(BASE/'result.json')))
    print(json.dumps(dict(status='completed',summaries=summaries),indent=2))

if __name__=='__main__':
    try:main()
    except Exception:
        import traceback
        write(BASE/'failure.json',dict(status='failed_CPU_analysis_no_policy_impact',utc=now(),error=traceback.format_exc()))
        raise
