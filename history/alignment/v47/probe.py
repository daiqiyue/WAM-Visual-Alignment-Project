"""One fixed pretrained-DINO-readout operation on existing development teacher features.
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
from v47.readout import load_readout

BASE = Path(__file__).resolve().parent
SOURCE = ROOT / 'alignment/v43'


def main():
    torch.set_num_threads(2);assert not torch.cuda.is_initialized()
    identity=json.loads((BASE/'plan.json').read_text())
    assert identity['identity_sha256']==digest({k:v for k,v in identity.items() if k!='identity_sha256'})
    for name,expected in identity['sources'].items():assert sha(ROOT/name)==expected,name
    plan = json.loads((SOURCE/'plan_v2.json').read_text())
    assert plan['identity_sha256'] == digest({k:v for k,v in plan.items() if k!='identity_sha256'})
    proof = json.loads((SOURCE/'revision_check_v2/result.json').read_text())
    assert proof['status']=='completed' and proof['plan_sha256']==plan['identity_sha256']
    original = list(csv.DictReader((SOURCE/'revision_check_v2/probe_results/measurements.csv').open()))
    original_index = {(r['pair_id'],int(r['RGB_offset']),r['camera']):r for r in original}
    features = SOURCE/'revision_check_v2/probe_results/features'
    assert not (BASE/'result.json').exists()
    cache={}; hashes={};rows=[]; max_reproduction_error=0.
    readout,readout_identity=load_readout();translated={}

    def transform_readout(value):
        key=value.data_ptr()
        if key not in translated:
            with torch.no_grad():
                result=readout(value[None],backbone_no_cls=True)[0]
            assert result.shape==(256,1024) and torch.isfinite(result).all()
            translated[key]=result
        return translated[key]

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
                for operation in ['raw','pretrained_DINO_readout']:
                    transform=(lambda x:x) if operation=='raw' else transform_readout
                    a,b=transform(raw_a),transform(raw_b)
                    a0,b0=transform(clean[0][v]),transform(ood[0][v])
                    delta=a-a0;delta_error=(b-b0)-delta
                    absolute=(b-a).norm()
                    r=dict(pair_id=item['pair_id'],task_index=item['task_index'],category=item['category'],RGB_offset=offset,
                        camera=camera,operation=operation,patch_cosine=float(F.cosine_similarity(a,b,dim=-1,eps=1e-8).mean()),
                        absolute_error_norm=float(absolute),absolute_relative_L2=float(absolute/a.norm().clamp_min(1e-8)),
                        delta_metrics_available=bool(raw_motion>1e-8))
                    if raw_motion>1e-8:
                        r.update(clean_temporal_fractional_change=float(delta.norm()/a0.norm().clamp_min(1e-8)),
                            absolute_error_over_own_clean_change=float(absolute/delta.norm().clamp_min(1e-8)),
                            delta_error_over_own_clean_change=float(delta_error.norm()/delta.norm().clamp_min(1e-8)))
                    rows.append(r)
    assert len(rows)==600 and len(cache)==350 and max_reproduction_error<1e-6
    first=plan['pairs'][0]
    with np.load(ROOT/first['npz'],allow_pickle=False) as arrays:
        initial=encode_existing(arrays['clean_rgb'][0,0]);future=encode_existing(arrays['clean_rgb'][1,0])
    with torch.no_grad():
        one=readout(initial[None],backbone_no_cls=True)
        with_dummy=readout(torch.cat([initial.new_zeros(1,1,768),initial[None]],1),backbone_no_cls=False)
    assert torch.equal(one,with_dummy)
    x=initial[None].clone().requires_grad_(True)
    teacher=transform_readout(future)[None].detach()
    value=1-F.cosine_similarity(readout(x,backbone_no_cls=True),teacher,dim=-1).mean()
    value.backward();assert x.grad is not None and torch.isfinite(x.grad).all() and x.grad.norm()>0
    assert all(p.grad is None for p in readout.parameters())
    gradient_probe=dict(CLS_drop_parity_exact=True,frozen_readout_all_parameter_grads_absent=True,
        input_gradient_norm=float(x.grad.norm()),probe_loss=float(value.detach()),
        source='existingclean0vs+2featurepair;nooptimizerupdates;notpolicygradienttest')
    discrimination=[]
    # Same view/time in all10tasks, paired correctcos vs mean9wrongtaskcos.
    grouped=collections.defaultdict(dict)
    for item in plan['pairs']:
        with np.load(ROOT/item['npz'],allow_pickle=False) as arrays:
            for t,offset in enumerate([0,2,4,6,8]):
                for v,camera in enumerate(['external','wrist']):
                    grouped[item['category'],offset,camera][item['task_index']]=(encode_existing(arrays['clean_rgb'][t,v]),encode_existing(arrays['perturbed_rgb'][t,v]))
    for (category,offset,camera),values in grouped.items():
        assert len(values)==10
        for operation in ['raw','pretrained_DINO_readout']:
            transform=(lambda x:x) if operation=='raw' else transform_readout
            clean_values={k:F.normalize(transform(v[0]),dim=-1) for k,v in values.items()}
            for task,pair in values.items():
                ood=F.normalize(transform(pair[1]),dim=-1)
                correct=float((ood*clean_values[task]).sum(-1).mean())
                wrong=[float((ood*v).sum(-1).mean()) for k,v in clean_values.items() if k!=task]
                discrimination.append(dict(category=category,RGB_offset=offset,camera=camera,operation=operation,task_index=task,
                    true_pair_cosine=correct,mean_wrong_task_cosine=statistics.mean(wrong),true_minus_wrong_margin=correct-statistics.mean(wrong),
                    correct_beats_all_wrong=bool(correct>max(wrong))))
    columns=list(dict.fromkeys(k for row in rows for k in row))
    with (BASE/'measurements.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader();writer.writerows(rows)
    metrics=['patch_cosine','absolute_relative_L2','clean_temporal_fractional_change','absolute_error_over_own_clean_change','delta_error_over_own_clean_change']
    summaries=[]
    for category in sorted({r['category'] for r in rows}):
        for camera in ['both','external','wrist']:
            for operation in ['raw','pretrained_DINO_readout']:
                subset=[r for r in rows if r['category']==category and r['operation']==operation and (camera=='both' or r['camera']==camera)]
                summary=dict(category=category,camera=camera,operation=operation,rows=len(subset),independent_tasks=10)
                for metric in metrics:
                    per_task=collections.defaultdict(list)
                    for r in subset:
                        if metric in r:per_task[r['task_index']].append(r[metric])
                    summary[metric]=statistics.mean(statistics.mean(values) for values in per_task.values())
                summaries.append(summary)
    result=dict(status='completed_CPU_diagnostic_only',utc=now(),CPU_job=os.environ['SLURM_JOB_ID'],
        probe_plan_sha256=identity['identity_sha256'],source_plan_sha256=plan['identity_sha256'],source_result_sha256=sha(SOURCE/'revision_check_v2/result.json'),
        source_features_sha256=hashes,source_script_sha256=sha(__file__),raw_cosine_reproduction_max_abs_error=max_reproduction_error,
        measured_rows=600,paired_sources=30,independent_tasks=10,unique_existing_features=350,summaries=summaries,
        operation='SinglepretrainedTheiaDINOv2-largereadout;strictloadfrozenofficialweights;no fitting/parameter sweep.',readout_identity=readout_identity,
        differentiability=gradient_probe,discrimination=discrimination,
        role='Existing exposed Long visual development diagnosis only. All OOD features remain isolated from training caches.',
        new_training_updates=0,new_teacher_encodings=0,new_GPU_compute=0,new_rendering=0,new_policy_rollouts=0,
        control_success=None,interpretation='Dimensionless errors use eachspace ownclean-motion norm; raw/translated feature norms orMSEnotcross-ranked. Paired discrimination doesnotprove semanticaccuracy orOODcontrol. Teacherloss-space candidate only, no student orpolicytrained. Sensorwristunchangednotrobustnessproof.')
    write(BASE/'result.json',result)
    lines=['# Theia预训练DINO输出层：已有特征的CPU诊断','',
        '原Theia实验有意使用encoder768维patch；本次比较同一权重的预训练DINO输出层，不把原实现称为漏加载错误。固定单一输出层，不重新编码图像、不拟合参数、不启动策略训练。','',
        '| 扰动 | 表示 | patch cosine | 绝对误差/自身clean时间变化 | clean时间相对变化 |',
        '|---|---|---:|---:|---:|']
    for r in summaries:
        if r['camera']=='both':lines.append(f"|{r['category']}|{r['operation']}|{r['patch_cosine']:.4f}|{r['absolute_error_over_own_clean_change']:.4f}|{r['clean_temporal_fractional_change']:.4f}|")
    lines+=['','raw网格14×14/768，readout网格16×16/1024。只比较各自空间内的cosine和无量纲误差，不用不同空间的MSE或范数排名。输出是Theia预测的DINO表示，不是运行真实DINO教师。','',
        'CPUFP32输出层读取已有BF16缓存，不能声称与将来GPU BF16训练数值完全一致。无CLS接口已按原类验证；冻结输出层输入梯度测试仅证明该层可微，不证明任何策略对齐梯度/性能。传感器腕部未变，分开报告。','',
        '附带同视角/时刻跨任务配对区分margin，防止将常量表示误称更鲁棒；它仍不是语义准确率。无新教师/编码/渲染/rollout或训练更新，所有OOD特征保持诊断隔离。','',
        '[全部结果/严格载入和梯度](result.json) · [600原始行](measurements.csv)']
    (BASE/'findings.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'status':result['status'],'rows':len(rows),'raw_reproduction_error':max_reproduction_error,'readout':readout_identity,'summaries':[r for r in summaries if r['camera']=='both']},indent=2))
    assert not torch.cuda.is_initialized()

if __name__=='__main__':main()
