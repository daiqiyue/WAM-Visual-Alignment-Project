"""Independent CPU aggregation of actual GPU scalar records, not GPU replay."""
import csv
import json
import math
import os
from pathlib import Path
import statistics
from v33.common import sha,write,now
from .common import BASE,plan

METRICS=['centered_logit_std','normalized_entropy','effective_token_fraction',
    'mean_max_probability','total_variation_from_uniform','centered_value_fraction',
    'attended_minus_uniform_value_fraction']


def main():
    p=plan();receipt=json.loads((BASE/'GPU_completed.json').read_text())
    assert sha(receipt['result'])==receipt['sha256']
    actual=json.loads(Path(receipt['result']).read_text())
    assert actual['plan_sha256']==p['identity_sha256'] and actual['model_parameters_unchanged']
    assert actual['loaded_checkpoint_sha256']==p['model']['sha256']
    assert actual['new_training_updates']==actual['new_rollouts']==actual['new_checkpoints']==0
    assert sha(actual['attention_jsonl'])==actual['attention_sha256']
    rows=[json.loads(line) for line in Path(actual['attention_jsonl']).read_text().splitlines()]
    expected={(i,r,reader,step) for i in p['validation_indices'] for r in p['routes'] for reader in range(8) for step in range(4)}
    keys=[(r['index'],r['route'],r['reader'],r['sampling_step']) for r in rows]
    assert len(rows)==len(set(keys))==1920 and set(keys)==expected
    windows=actual['windows'];assert len(windows)==60
    assert {(r['index'],r['route']) for r in windows}=={(i,r) for i in p['validation_indices'] for r in p['routes']}
    assert all(r['observer_actions_exact'] and r['observer_RNG_exact'] and r['FM_absolute_difference']<=1e-5 for r in windows)
    assert all(r['observed_SDPA_relative_L2']<=.01 for r in rows)
    assert all(math.isfinite(r[m]) for r in rows for m in METRICS)
    summary=[]
    for route in p['routes']:
        for reader in ['all',*range(8)]:
            selected=[r for r in rows if r['route']==route and (reader=='all' or r['reader']==reader)]
            summary.append(dict(route=route,reader=reader,windows=20,
                **{m:statistics.mean(r[m] for r in selected) for m in METRICS}))
    table=BASE/'reader_summary.csv'
    with table.open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(summary[0]));writer.writeheader();writer.writerows(summary)
    perwindow=[]
    for index in p['validation_indices']:
        for route in p['routes']:
            rr=[r for r in rows if r['index']==index and r['route']==route]
            perwindow.append(dict(index=index,route=route,sample=rr[0]['sample'],
                **{m:statistics.mean(r[m] for r in rr) for m in METRICS}))
    with (BASE/'window_summary.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(perwindow[0]));writer.writeheader();writer.writerows(perwindow)
    lines=['# 32-token动作读取诊断：真实只读结果','',f'UTC {now()}。GPU {actual["GPU_job"]} 完成；本CPU仅复核来源、覆盖和汇总标量，没有重新执行GPU张量计算。',
        '', '同一个none20k checkpoint，预先固定20个clean验证窗口/10episodes，3条输入路径、8个读取层、4步动作采样，共1920行。每条路径观测前后动作及RNG精确一致；60项动作FM重现历史点，模型参数指纹未改变。0训练更新、0新闭环、0新checkpoint。',
        '', '| 输入路径 | 归一化attention entropy | 有效token数/总数 | 与均匀注意力的TV距离 | token间V变化/整体V RMS | 加权输出偏离均匀均值/整体V RMS |',
        '|---|---:|---:|---:|---:|---:|']
    for r in summary:
        if r['reader']=='all':lines.append(f'| {r["route"]} | {r["normalized_entropy"]:.6f} | {r["effective_token_fraction"]:.6f} | {r["total_variation_from_uniform"]:.6f} | {r["centered_value_fraction"]:.6f} | {r["attended_minus_uniform_value_fraction"]:.6f} |')
    lines+=['','以上对8个action query求统计，排除proprio query0；先逐head/query算entropy，FP32重建概率仅作诊断，实际仍由未修改的BF16 SDPA产生动作。各层原始点与全部20窗保留，不按结果选择层或窗口；1920行不是1920个独立示范。',
        '', '## 解释边界', '',
        '- 均匀attention仍可以传递随观察变化的value均值；高entropy不等于没有视觉信息，也不证明没有动作作用。',
        '- token间value变化与注意力选择性帮助区分只看memory RMS的解释，但不能据相关性证明唯一根因。',
        '- 直接池化32改变空间精度；它与学习32也不是仅改变scale的控制。',
        '- CPU真实vendor缩小宽度测试显示memory permutation与均匀复制保持采样输出至预锁容差；这是cross-attention性质，不能外推为空间pooling无损。',
        '- 当前仍不增加训练，不改变精度、教师、归一化、action head或融合。旧32失败及20k历史结果保留；该诊断不能计作OOD改善。',
        '', '逐层统计：reader_summary.csv；逐窗口统计：window_summary.csv；全部真实GPU标量：'+actual['attention_jsonl']]
    (BASE/'findings.md').write_text('\n'.join(lines)+'\n')
    write(BASE/'completed.json',dict(status='completed_GPU_and_independent_CPU_readonly_attention_diagnosis',
        utc=now(),CPU_job=os.environ['SLURM_JOB_ID'],GPU_job=actual['GPU_job'],
        GPU_result=receipt,plan_sha256=p['identity_sha256'],rows=1920,windows=20,episodes=10,
        full_C0_and_old_trained_weights=True,training_held=True,new_training_updates=0,new_rollouts=0,
        all_source_hashes_unchanged=True,report=str(BASE/'findings.md'),summary=summary))
    print('READ_ONLY_ATTENTION_CPU_COMPLETE',flush=True)


if __name__=='__main__':main()
