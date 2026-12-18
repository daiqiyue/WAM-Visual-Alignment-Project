"""All300 rows and paired-task retrieval, frozen-teacher diagnosis only."""
import collections
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from .common import ROOT,BASE,plan,now,sha,write

def main():
    identity=plan();pre=json.loads((BASE/'preflight_completed.json').read_text())
    new=json.loads((BASE/'result.json').read_text());old=json.loads((ROOT/'alignment/v43/revision_check_v2/result.json').read_text())
    assert new['status']==old['status']=='completed'
    assert sha(new['measurements'])==new['measurements_sha256'] and sha(old['measurements'])==old['measurements_sha256']
    read=lambda path:list(csv.DictReader(Path(path).open()))
    rows={'DINOv3_patch':read(new['measurements']),'Theia_encoder':read(old['measurements'])}
    key=lambda r:(r['pair_id'],r['camera'],r['RGB_offset'])
    keyed={teacher:{key(r):r for r in values} for teacher,values in rows.items()}
    assert all(len(values)==300 for values in rows.values()) and set(keyed['DINOv3_patch'])==set(keyed['Theia_encoder'])
    for k in keyed['DINOv3_patch']:
        a,b=keyed['DINOv3_patch'][k],keyed['Theia_encoder'][k]
        assert a['task_index']==b['task_index'] and a['category']==b['category']
        assert abs(float(a['RGB_RMSE_0to1'])-float(b['RGB_RMSE_0to1']))<1e-9
    metrics=['patch_cosine','pooled_feature_cosine','absolute_error_over_same_clean_change','delta_error_over_clean_change','relation_Gram_MSE']
    comparisons=[]
    for category in ['Light Conditions','Background Textures','Sensor Noise']:
        for camera in ['both','external','wrist']:
            r=dict(category=category,camera=camera,independent_tasks=10)
            for teacher,values in rows.items():
                selected=[v for v in values if v['category']==category and (camera=='both' or v['camera']==camera)]
                result={}
                other='Theia_encoder' if teacher=='DINOv3_patch' else 'DINOv3_patch'
                result['own_delta_available_rows']=sum(v.get('delta_error_over_clean_change') not in ['',None] for v in selected)
                for metric in metrics:
                    groups=collections.defaultdict(list)
                    for v in selected:
                        if metric in ['absolute_error_over_same_clean_change','delta_error_over_clean_change'] and keyed[other][key(v)].get(metric) in ['',None]:continue
                        if v.get(metric) not in ['',None]:groups[int(v['task_index'])].append(float(v[metric]))
                    result[metric]=float(np.mean([np.mean(g) for g in groups.values()])) if groups else None
                    if metric=='delta_error_over_clean_change':result['paired_delta_available_rows']=sum(len(g) for g in groups.values())
                r[teacher]=result
            comparisons.append(r)
    # Use exact existing RGB keys; never relabel correct pairs as semantic truth.
    samples=[]
    for pair in identity['pairs']:
        with np.load(ROOT/pair['npz'],allow_pickle=False) as arrays:
            a,b=arrays['clean_rgb'],arrays['perturbed_rgb']
            for t,offset in enumerate([0,2,4,6,8]):
                for v,camera in enumerate(['external','wrist']):
                    hashes=[hashlib.sha256(np.ascontiguousarray(x[t,v]).tobytes()).hexdigest() for x in [a,b]]
                    samples.append(dict(category=pair['category'],task_index=pair['task_index'],camera=camera,RGB_offset=offset,clean=hashes[0],ood=hashes[1]))
    feature_sources={};retrieval=[]
    for teacher,source in [('DINOv3_patch',new),('Theia_encoder',old)]:
        folder=Path(source['measurements']).parent/'features';pooled={}
        for keyhash in {s[k] for s in samples for k in ['clean','ood']}:
            path=folder/(keyhash+'.pt')
            if teacher=='Theia_encoder':assert sha(path)==pre['reference_feature_sources'][keyhash]['sha256']
            value=torch.load(path,map_location='cpu',weights_only=False)
            assert value['RGB_sha256']==keyhash and value['role']=='evaluation only, never a training target cache'
            assert value['teacher_identity']==source['teacher_identity']
            feature=value['feature'].float();assert feature.shape==(196,768) and torch.isfinite(feature).all()
            pooled[keyhash]=F.normalize(feature.mean(0),dim=0)
            feature_sources[str(path)]=sha(path)
        for sample in samples:
            true=float(pooled[sample['clean']]@pooled[sample['ood']])
            original=keyed[teacher][next(k for k,v in keyed[teacher].items() if int(v['task_index'])==sample['task_index'] and v['category']==sample['category'] and v['camera']==sample['camera'] and int(v['RGB_offset'])==sample['RGB_offset'])]
            assert abs(true-float(original['pooled_feature_cosine']))<1e-5
            others=[s for s in samples if all(s[k]==sample[k] for k in ['category','camera','RGB_offset']) and s['task_index']!=sample['task_index']]
            assert len(others)==9
            wrong=[float(pooled[s['clean']]@pooled[sample['ood']]) for s in others]
            retrieval.append(dict(teacher=teacher,**{k:sample[k] for k in ['category','task_index','camera','RGB_offset']},correct_cosine=true,mean_wrong_cosine=float(np.mean(wrong)),
                margin=true-float(np.mean(wrong)),correct_beats_all_wrong=bool(true>max(wrong)),duplicate_clean_RGB_in_negatives=any(s['clean']==sample['clean'] for s in others)))
    summaries=[]
    for teacher in rows:
        for category in ['Light Conditions','Background Textures','Sensor Noise']:
            for camera in ['external','wrist']:
                selected=[r for r in retrieval if r['teacher']==teacher and r['category']==category and r['camera']==camera]
                assert len(selected)==50
                summaries.append(dict(teacher=teacher,category=category,camera=camera,correlated_view_time_rows=50,independent_tasks=10,
                    top1_correct=sum(r['correct_beats_all_wrong'] for r in selected),mean_margin=float(np.mean([r['margin'] for r in selected])),duplicate_negative_rows=sum(r['duplicate_clean_RGB_in_negatives'] for r in selected)))
    output=Path(new['measurements']).parent
    with (output/'paired_task_retrieval.csv').open('w') as stream:
        w=csv.DictWriter(stream,fieldnames=list(retrieval[0]));w.writeheader();w.writerows(retrieval)
    result=dict(status='completed',utc=now(),plan_sha256=identity['identity_sha256'],comparisons=comparisons,retrieval=summaries,feature_sources_sha256=feature_sources,
        new_training=0,new_rollouts=0,new_teacher_encoding_in_this_CPU_analysis=0,
        limitations='Same exposed30developmentpairs/10tasks, not semantic groundtruth or policy benefit. Different pretrained teachers and appropriate preprocessing; not a pure layer/precision ablation. Sensor wrist RGB unchanged. No automatic policy admission.')
    write(output/'teacher_comparison.json',result)
    lines=['# 已有DINOv3密集patch与Theia的同状态诊断','',
        '复用同一批30对/10任务、五时刻/两相机图像。只新提取冻结DINOv3的patch，Theia完全复用缓存；无策略、训练或新rollout。', '',
        '| 类别/相机 | Theia patch cosine | DINOv3 patch cosine | Theia绝对误差/自身clean变化 | DINOv3同指标 | Theia动态误差比 | DINOv3动态误差比 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for r in comparisons:
        a,b=r['Theia_encoder'],r['DINOv3_patch']
        fmt=lambda v:'unavailable' if v is None else f'{v:.4f}'
        values=[a['patch_cosine'],b['patch_cosine'],a['absolute_error_over_same_clean_change'],b['absolute_error_over_same_clean_change'],a['delta_error_over_clean_change'],b['delta_error_over_clean_change']]
        lines.append(f"|{r['category']}/{r['camera']}|"+'|'.join(fmt(v) for v in values)+'|')
    lines+=['','所有分组先任务内平均，再跨可测任务平均，独立任务总数10。比值只在两个教师均有非零clean变化的相同点比较；各自和成对可用行数完整保留于JSON。零变化delta记unavailable，不插值；不同教师MSE不直接排名。更高cosine或更低比值不证明信息更丰富或控制受益。传感器腕部RGB不变，零误差不算鲁棒性。','','| 教师 | 类别/相机 | 正确配对优于9其他任务 | 平均配对margin |','|---|---|---:|---:|']
    for r in summaries:lines.append(f"|{r['teacher']}|{r['category']}/{r['camera']}|{r['top1_correct']}/50|{r['mean_margin']:.4f}|")
    lines+=['','50个时间/视角点相关，只来自10任务；这是相同场景配对检索，不能当作任务语义准确率。完整所有点、负例重复计数及来源保留。','',
        'DINOv3使用已有B/16权重、FP32权重/BF16 autocast，去掉CLS和4个register，保留原生14×14 patch；当前Robust-WAM使用CLS且权重BF16，不能声称本诊断与其读出路径逐位等价。两相机独立full-frame area224+ImageNet；Theia使用自己的固定处理器，教师和预处理差异均记录，不声称单一loss因果效果。', '',
        '**本报告不自动准入策略训练。** 后续须实际审阅稳定性与信息保留，再决定是否做clean-only小样本拟合、梯度、恢复和无泄漏检查。OOD特征保存在独立诊断目录，绝不进入训练缓存。', '',
        '[全部原始300行](probe_results/measurements.csv) · [配对检索全部点](probe_results/paired_task_retrieval.csv) · [完整比较](probe_results/teacher_comparison.json)', '']
    (BASE/'comparison_findings.md').write_text('\n'.join(lines))
    write(BASE/'comparison_completed.json',dict(status='completed',utc=now(),comparison=str(output/'teacher_comparison.json'),comparison_sha256=sha(output/'teacher_comparison.json')))
    print(json.dumps(dict(status='completed_teacher_comparison',comparisons=len(comparisons),retrieval_rows=len(retrieval))))
