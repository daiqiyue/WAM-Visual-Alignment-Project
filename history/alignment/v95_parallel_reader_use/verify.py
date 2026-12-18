"""Independent CPU checks of saved actions, additions, source and deployment."""
import csv
import json
import os
from pathlib import Path
from collections import defaultdict
import numpy as np
from v33.common import ROOT, sha, digest, write, now

BASE = Path(__file__).resolve().parent


def read_csv(path):
    with Path(path).open() as stream:
        return list(csv.DictReader(stream))


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    review = json.loads((BASE / 'verification_plan.json').read_text())
    assert review['identity_sha256'] == digest({k:v for k,v in review.items() if k != 'identity_sha256'})
    for name, expected in review['sources'].items():
        assert sha(ROOT / name) == expected, name
    plan = json.loads((BASE / 'plan.json').read_text())
    jobs = json.loads((BASE / 'jobs.json').read_text())
    out = BASE / ('GPU_' + str(jobs['GPU_job']))
    result = json.loads((out / 'completed.json').read_text())
    assert result['status'] == 'completed_fixed5000_clean_window_action_and_addition_diagnostic'
    assert result['plan_sha256'] == plan['identity_sha256']
    assert result['completed_windows'] == result['expected_windows'] == 60
    assert result['new_training_updates'] == result['new_rollouts'] == 0
    for name, expected in result['files'].items():
        assert sha(out / name) == expected, name
    actions = read_csv(out / 'actions.csv')
    deltas = read_csv(out / 'paired_action_differences.csv')
    additions = read_csv(out / 'layer_additions.csv')
    assert len(actions) == 3*20*4*8 and len(deltas) == 3*20*2 and len(additions) == 3*20*4*32
    training = json.loads((ROOT / 'alignment/v93_parallel_predictive_main/completed.json').read_text())
    lookup = defaultdict(dict)
    for row in actions:
        key = (row['arm'],int(row['index']),row['condition'])
        step = int(row['chunk_step']); assert step not in lookup[key]
        value = np.array([float(row[f'a{i}']) for i in range(7)], dtype=np.float64)
        assert np.isfinite(value).all()
        lookup[key][step] = value
    output, window_sources = [], {}
    for arm in plan['arms']:
        trained = next(r for r in training['results'] if r['arm'] == arm)
        point = next(r['receipt'] for r in trained['checkpoints'] if r['step'] == 5000)
        contract = json.loads((out / arm / 'inference_contract.json').read_text())
        assert contract['checkpoint_sha256'] == point['sha256'] and contract['checkpoint_step'] == 5000
        assert contract['teacher_and_loss_heads_removed'] and not contract['online_teacher']
        assert contract['loss_head_removal_physical_actions_exact'] and contract['native784_and_parallel32_retained']
        prior = Path(point['path']).parent / 'validation_full_00000.json'
        prior_rows = {r['index']:r for r in json.loads(prior.read_text())['samples']}
        window_sources[arm] = dict(path=str(prior),sha256=sha(prior))
        for index in plan['validation_indices']:
            sample = prior_rows[index]
            for condition in plan['conditions']:
                group = [r for r in actions if r['arm']==arm and int(r['index'])==index and r['condition']==condition]
                assert len(group)==8 and all(r['sample']==sample['sample'] and int(r['task_index'])==sample['task_index'] for r in group)
                assert sorted(lookup[arm,index,condition]) == list(range(8))
            values = {c:np.stack([lookup[arm,index,c][step] for step in range(8)]) for c in plan['conditions']}
            assert values['native'].tobytes() == values['native_replay'].tobytes()
            for condition in ('zero_states','zero_response'):
                delta = values[condition] - values['native']
                row = next(r for r in deltas if r['arm']==arm and int(r['index'])==index and r['condition']==condition)
                assert abs(float(row['motion6_RMSE'])-np.sqrt(np.square(delta[:,:6]).mean())) < 1e-12
                assert abs(float(row['motion6_max_absolute_change'])-np.abs(delta[:,:6]).max()) < 1e-12
                assert int(row['gripper_decision_changes']) == np.count_nonzero(delta[:,6])
            for condition in plan['conditions']:
                group = [r for r in additions if r['arm']==arm and int(r['index'])==index and r['condition']==condition]
                assert len(group)==32 and {(int(r['reader']),int(r['sample_step'])) for r in group}=={(i,s) for i in range(8) for s in range(4)}
                assert all(r['native_dtype']=='torch.bfloat16' and int(r['query_length'])==9 and int(r['native_memory_tokens'])==784 for r in group)
                if condition=='zero_response':
                    assert all(float(r['applied_branch_RMS'])==float(r['effective_added_RMS'])==int(r['representably_changed_elements'])==0 for r in group)
        native = [r for r in additions if r['arm']==arm and r['condition']=='native']
        elements = sum(int(r['elements']) for r in native)
        changed = sum(int(r['representably_changed_elements']) for r in native)/elements
        fp32 = sum(int(r['FP32_sum_of_cast_delta_changed_elements']) for r in native)/elements
        row = dict(arm=arm, BF16_addition_changed_fraction=changed, FP32_sum_changed_fraction=fp32,
            mean_native_RMS=float(np.mean([float(r['native_RMS']) for r in native])),
            mean_raw_branch_RMS=float(np.mean([float(r['raw_branch_RMS']) for r in native])),
            mean_effective_added_RMS=float(np.mean([float(r['effective_added_RMS']) for r in native])))
        for condition in ('zero_states','zero_response'):
            chosen = [r for r in deltas if r['arm']==arm and r['condition']==condition]
            row[condition] = dict(windows_with_action_change=sum(r['physical_chunks_exact']=='False' for r in chosen),
                windows=20, mean_motion6_RMSE=float(np.mean([float(r['motion6_RMSE']) for r in chosen])),
                gripper_decision_changes=sum(int(r['gripper_decision_changes']) for r in chosen))
        output.append(row)
    proof = dict(status='completed_independent_CPU_trained_reader_diagnostic_audit', utc=now(),
        CPU_job=os.environ.get('SLURM_JOB_ID'), GPU_job=jobs['GPU_job'],
        verification_plan_sha256=review['identity_sha256'], GPU_result_sha256=sha(out/'completed.json'),
        sampled_validation_sources=window_sources, raw_actions=1920, raw_additions=7680,
        all60_native_replay_chunks_byte_exact=True, native_BF16_dtype_measured=True,
        all_raw_action_differences_recomputed=True, new_training_updates=0, new_rollouts=0,
        results=output, limitations=result['limitation'])
    assert not (BASE/'completed.json').exists()
    write(BASE/'completed.json',proof)
    lines=['# 已训练并行32分支：固定clean观察下的动作与数值诊断','',
        '三组固定5000 checkpoint；同20个clean验证窗口，非新闭环实验，不改精度或权重。',
        'native重放60/60逐字节一致，实际加法位置均为BF16；CPU独立重算所有动作差值。','',
        '| 模型 | BF16相加后变化元素比例 | FP32加同一cast残差的变化比例 | 置零32状态后动作变化窗口 | 关闭整个并行响应后动作变化窗口 |',
        '|---|---:|---:|---:|---:|']
    for r in output:
        lines.append(f"|{r['arm']}|{100*r['BF16_addition_changed_fraction']:.3f}%|{100*r['FP32_sum_changed_fraction']:.3f}%|{r['zero_states']['windows_with_action_change']}/20|{r['zero_response']['windows_with_action_change']}/20|")
    lines += ['', 'RMS位置为原action attention输出与额外并行attention响应相加处，原784 memory和原多层残差保留。原始逐层RMS、实际改变元素数、动作数组和配对差值在GPU目录CSV。',
        '', '关闭整个并行响应不是只移除未来；32状态包含两个未来组，没有T0组。置零状态也产生分布变化。动作改变不能直接解释为改善控制；BF16吞掉部分变化也不能单独认定是故障根因。本轮没有放大残差、改精度或启动续训。']
    (BASE/'findings.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(output),flush=True)


if __name__=='__main__':
    main()
