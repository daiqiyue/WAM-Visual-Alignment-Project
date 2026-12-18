"""Descriptive CPU algebra on the20 existing C0 auxiliary gradient records."""
import csv
from datetime import datetime,timezone
import json
import math
from pathlib import Path
import statistics
from v21.common import read,sha

HERE=Path(__file__).resolve().parent
BASE=HERE.parent


def main():
    path=BASE/'outputs/mechanism_attempt0/GPU_result.json'
    result=read(path);admission=read(BASE/'evidence/mechanism_admission.json')
    assert result['passed'] and admission['passed']
    assert result['actual_optimizer_updates']==result['new_rollouts']==0
    assert len(result['samples'])==20 and result['coefficient']==read(BASE/'evidence/training_plan.json')['alignment_weight']
    groups=['video_LoRA','readers','action_LoRA'];rows=[]
    assert sum(result['trainable_tensor_groups'].values())==336
    for sample in result['samples']:
        norms=sample['auxiliary_group_gradient_norms'];assert set(norms)==set(groups)
        total=sum(v*v for v in norms.values())
        assert total>0 and math.isclose(math.sqrt(total),sample['auxiliary_gradient_norm'],rel_tol=2e-6)
        for group in groups:
            rows.append(dict(sample=sample['sample'],task_index=sample['task_index'],branch=sample['branch'],
                training_source_index=sample['training_source_index'],group=group,norm=norms[group],
                squared_norm_share=norms[group]**2/total,weighted_norm=result['coefficient']*norms[group]))
    aggregates=[]
    for branch in ['ALL']+sorted({r['branch'] for r in rows}):
        for group in groups:
            part=[r for r in rows if r['group']==group and (branch=='ALL' or r['branch']==branch)]
            fractions=[r['squared_norm_share'] for r in part]
            aggregates.append(dict(branch=branch,group=group,windows=len(part),
                norm_median=statistics.median(r['norm'] for r in part),
                squared_norm_share_median=statistics.median(fractions),
                squared_norm_share_min=min(fractions),squared_norm_share_max=max(fractions)))
    ev=HERE/'evidence'
    for name,values in [('all20_group_records.csv',rows),('all_group_statistics.csv',aggregates)]:
        with (ev/name).open('x') as f:
            writer=csv.DictWriter(f,fieldnames=list(values[0]));writer.writeheader();writer.writerows(values)
    report=dict(state='completed_CPU_existing20_aux_gradient_group_algebra',checked_UTC=datetime.now(timezone.utc).isoformat(),
        source_GPU_job=result['GPU_job'],source_result_sha256=sha(path),source_admission_sha256=sha(BASE/'evidence/mechanism_admission.json'),
        source_code_sha256=sha(Path(__file__)),windows=20,unique_training_episodes=20,
        tensor_groups=result['trainable_tensor_groups'],aggregates=aggregates,
        new_GPU_jobs=0,new_training_updates=0,new_rollouts=0,
        group_specific_main_gradient_norms='unavailable in these records; do not infer aux/main group ratios',
        limits='At C0 only; squared Euclidean parameter-gradient norms. Not AdamW effective updates, representation information, sensitivity, or causal control contribution. Per-window medians need not sum exactly to1. Action gradients are direct and video/readers also have gradients.',
        goal_achieved=False)
    with (ev/'summary.json').open('x') as f:json.dump(report,f,indent=2)
    lines=['# 现有20训练窗口的辅助梯度分组','',
        '只读C0标定记录，不新增GPU、训练或rollout，不改当前权重。每个窗口先将三个互斥参数组的梯度平方范数归一化，再对窗口汇总。',
        '| Scope | Group | Windows | Median squared gradient share | Range |',
        '|---|---|---:|---:|---:|']
    for r in aggregates:
        lines.append(f"| {r['branch']} | {r['group']} | {r['windows']} | {100*r['squared_norm_share_median']:.3f}% | {100*r['squared_norm_share_min']:.3f}–{100*r['squared_norm_share_max']:.3f}% |")
    lines+=['','这里说明新目标在参数梯度空间中直接作用于动作LoRA，不能把未来可能的收益全归因于视觉表示。三个组均非零，也不能因此宣布视觉作用很强。',
        '这些比例不是AdamW实际更新量、表示信息量或控制因果贡献；不同参数组维度/尺度也不同。现有记录不含各组主动作梯度，分组aux/main比值unavailable。',
        '只在C0测量过20个固定训练窗口，不能代表训练后期。当前5000训练及闭环协议保持不变；不据此自动扫权重或路由。']
    (ev/'findings_zh.md').write_text('\n\n'.join(lines)+'\n')
    print({k:v for k,v in report.items() if k!='aggregates'})


if __name__=='__main__':main()
