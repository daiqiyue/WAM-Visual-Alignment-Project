"""Existing endpoint parameter differences; no model or simulator creation."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = BASE.parent.parent
OLD = BASE.parent / 'native_kv_alignment_followup'
CONTRASTS = [('weight_001', 'matched_native'), ('weight_01', 'matched_native'),
             ('weight_01', 'weight_001')]
COUNTS = dict(video_lora=3440640, bridge=4244480,
              action_query_lora=196608, action_value_lora=278528)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    assert not path.exists(), path
    path.write_text(json.dumps(data, indent=2) + '\n')


def prepare():
    science = read(BASE / 'segmented_plan.json')
    points = {name: science[key] for name, key in
              [('common_10k', 'initialization'), ('matched_native', 'matched_native_endpoint')]}
    for name, folder in [('weight_001', OLD), ('weight_01', BASE)]:
        result = read(folder / 'training_verified.json')['result']
        points[name] = dict(step=15000, receipt=result['checkpoint'], fingerprint=result['fingerprint'])
    paths = [Path(__file__), HERE / 'CPU.sbatch', BASE / 'segmented_plan.json',
             BASE / 'training_verified.json', OLD / 'training_verified.json',
             OLD / 'checkpoint_effect.py']
    write(HERE / 'plan.json', dict(
        created_utc=datetime.now(timezone.utc).isoformat(), points=points,
        sources={str(p): sha(p) for p in paths}, contrasts=CONTRASTS,
        expected_parameter_counts=COUNTS, expected_tensors=336,
        selection='All trainable tensors in the common10k and three locked15k endpoints; no OOD or validation outcome selection.',
        condition='candidate15k minus control15k',
        baseline='control15k minus common10k; high-vs-low uses low15k as control.',
        effective_LoRA='FP64 mathematical B@A, same scale1; not a deployment forward.',
        scope='Accumulated optimizer-trajectory differences, including ordinary-loss interactions; not an isolated auxiliary update, BF16 representation change or control benefit.',
        new_training_updates=0, new_GPU_calls=0, new_rollouts=0))


def run():
    assert os.environ.get('SLURM_JOB_PARTITION') == 'ice-cpu'
    assert os.environ['SLURM_JOB_ID'].isdecimal() and not os.environ.get('CUDA_VISIBLE_DEVICES')
    started = time.monotonic()
    plan = read(HERE / 'plan.json')
    assert all(sha(p) == expected for p, expected in plan['sources'].items())
    import torch
    from native_kv_alignment_followup.checkpoint_effect import load, group, measure, combine, fingerprint
    torch.set_num_threads(2)
    out = HERE / ('CPU_' + os.environ['SLURM_JOB_ID']); out.mkdir()
    payloads = {}; params = {}
    for label, point in plan['points'].items():
        payload = load(point['receipt'])
        assert payload['step'] == point['step']
        values = payload['parameters']
        assert len(values) == plan['expected_tensors']
        assert all(v.dtype == torch.float32 and torch.isfinite(v).all() for v in values.values())
        assert fingerprint(values) == point['fingerprint'], label
        counts = Counter()
        for name, value in values.items(): counts[group(name)] += value.numel()
        assert dict(counts) == plan['expected_parameter_counts'], (label, counts)
        params[label] = values
        payloads[label] = dict(step=payload['step'], optimizer_steps=dict(Counter(
            str(int(v['step'])) for v in payload['optimizer']['state'].values())))
        del payload
    parent = params['common_10k']
    assert all(p.keys() == parent.keys() for p in params.values())
    results = {}
    for candidate, control in plan['contrasts']:
        rows = []; products = []
        for name, value in parent.items():
            old, new = params[control][name], params[candidate][name]
            assert value.shape == old.shape == new.shape
            rows.append(dict(name=name, group=group(name), shape=list(value.shape),
                             **measure(value, old, new)))
            if name.endswith('.lora_A'):
                other = name[:-len('lora_A')] + 'lora_B'
                a0, ab, ac = (params[k][name].double() for k in ('common_10k', control, candidate))
                b0, bb, bc = (params[k][other].double() for k in ('common_10k', control, candidate))
                assert b0.shape[1] == a0.shape[0] == 8
                db = (bb-b0) @ ab + b0 @ (ab-a0)
                dc = (bc-bb) @ ac + bb @ (ac-ab)
                products.append(dict(name=name[:-len('.lora_A')], group=group(name),
                                     **measure(torch.zeros_like(db), db, db+dc)))
                del db, dc
        aggregate = lambda entries: {g: combine([r for r in entries if r['group'] == g])
                                      for g in sorted({r['group'] for r in entries})}
        results[candidate + '_minus_' + control] = dict(
            grouped_parameters=aggregate(rows), grouped_scale1_LoRA_products=aggregate(products),
            parameter_rows=rows, effective_LoRA_rows=products)
    snapshots = out / 'inputs'; snapshots.mkdir()
    for path in [Path(__file__), HERE / 'CPU.sbatch', HERE / 'plan.json', OLD / 'checkpoint_effect.py']:
        shutil.copyfile(path, snapshots / path.name)
    write(out / 'summary.json', dict(
        CPU_job=os.environ['SLURM_JOB_ID'], completed_utc=datetime.now(timezone.utc).isoformat(),
        plan_sha256=sha(HERE / 'plan.json'), results=results, optimizer_step_counts=payloads,
        checkpoint_sha256={k: p['receipt']['sha256'] for k, p in plan['points'].items()},
        elapsed_seconds=time.monotonic()-started, scope=plan['scope'],
        new_optimizer_updates=0, GPU_calls=0, new_rollouts=0, Shared_asset_writes=0))
    lines = ['# 锁定终点的模块参数变化（CPU实测）', '',
             '读取共同10k与三个15k checkpoint；336个FP32张量、8,160,256参数，全部来源SHA和已有指纹一致。'
             '对比是完整5000步后的累积轨迹差，包含主损失与AdamW的交互，不能解释为单独辅助梯度。', '',
             '| 候选减对照 | 测量 | 模块 | 差值RMS | 差值/对照更新L2 |', '|---|---|---|---:|---:|']
    for contrast, measurements in results.items():
        for kind in ('grouped_parameters', 'grouped_scale1_LoRA_products'):
            for component, row in measurements[kind].items():
                ratio = row['condition_to_baseline_update_l2']
                value = f'{ratio:.6g}' if ratio is not None else 'unavailable'
                lines.append(f"| {contrast} | {kind} | {component} | {row['condition_rms']:.6g} | {value} |")
    lines += ['', '分母为对照15k减共同10k；因此高权重减低权重那组的分母是低权重自身更新。'
              'B@A是在FP64中计算的数学有效权重差，scale1；桥接器直接用其原始参数变化。'
              '不同模块的绝对范数不能当作重要性排名，LoRA因子范数与有效矩阵范数也不能混用。', '',
              '本结果不证明BF16特征、输出动作或任务成功率变化；不改变当前固定开发评测。'
              '0新增训练/GPU/模型/仿真调用，0Shared写入，原checkpoint保持不变。', '',
              '[完整逐张量数据、原始范数与来源](summary.json)。', '']
    (out / 'findings.md').write_text('\n'.join(lines))
    write(HERE / 'LATEST.json', dict(path=str(out), CPU_job=os.environ['SLURM_JOB_ID'],
                                    summary_sha256=sha(out / 'summary.json'), status='completed'))
    print('EXISTING_ENDPOINT_PARAMETER_ANALYSIS_COMPLETED', out, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('stage', choices=('prepare', 'run'))
    args = parser.parse_args(); (prepare if args.stage == 'prepare' else run)()
