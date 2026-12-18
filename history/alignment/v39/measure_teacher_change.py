"""CPU-only repeat-current reference on every prelocked validation target."""
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from v33.common import ROOT, digest, now, sha, write

BASE = ROOT / 'alignment/v39'


def main():
    torch.set_num_threads(1)
    plan = json.loads((BASE / 'teacher_change_plan.json').read_text())
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    for path, expected in plan['sources'].items():
        assert sha(ROOT / path) == expected
    identity = json.loads(Path(plan['teacher_identity_file']).read_text())
    teacher_hash = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    assert identity['revision'] == plan['teacher_revision']
    rows, files = [], []
    for sample in plan['samples']:
        for camera in [0, 1]:
            values = []
            for offset in [0, 2]:
                path = Path(plan['cache']) / f"validation_e{sample['episode']}_f{sample['frame']+offset}_v{camera}.pt"
                before = sha(path)
                item = torch.load(path, map_location='cpu', weights_only=False)
                assert item['teacher_identity'] == teacher_hash
                assert isinstance(item['rgb_sha256'], str) and len(item['rgb_sha256']) == 64
                feature = item['feature'].float()
                assert feature.shape == (14, 14, 768) and torch.isfinite(feature).all()
                assert before == sha(path)
                files.append(dict(path=str(path), sha256=before))
                values.append(feature.reshape(196, 768))
            current, future = values
            difference = future - current
            patch_energy = difference.square().sum(-1)
            total = float(patch_energy.sum())
            top20_share = float(patch_energy.topk(20).values.sum()) / total if total else 0.
            rows.append(dict(sample=sample['sample'], episode=sample['episode'], task=sample['task'],
                camera=['external', 'wrist'][camera], repeat_current_cosine=float(F.cosine_similarity(current, future, dim=-1).mean()),
                repeat_current_MSE=float(difference.square().mean()), zero_delta_MSE=float(difference.square().mean()),
                relative_L2=float(difference.norm() / future.norm().clamp_min(1e-12)),
                top20_of196_patches_temporal_energy_share=top20_share,
                exact_equal_elements_fraction=float(current.eq(future).float().mean())))
    assert len(rows) == 284 and len({row['episode'] for row in rows}) == 71
    summaries = {}
    for camera in ['external', 'wrist', 'both']:
        group = rows if camera == 'both' else [row for row in rows if row['camera'] == camera]
        summaries[camera] = dict(samples=len(group))
        for metric in ['repeat_current_cosine', 'repeat_current_MSE', 'relative_L2',
                       'top20_of196_patches_temporal_energy_share', 'exact_equal_elements_fraction']:
            values = np.array([row[metric] for row in group])
            summaries[camera][metric] = dict(mean=float(values.mean()), median=float(np.median(values)),
                q10=float(np.quantile(values, .1)), q90=float(np.quantile(values, .9)))
    destination = BASE / 'teacher_change'
    destination.mkdir(exist_ok=False)
    with (destination / 'per_window_view.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    write(destination / 'result.json', dict(status='completed', utc=now(), job=os.environ['SLURM_JOB_ID'],
        plan_sha256=plan['identity_sha256'], windows=142, episodes=71, views=2,
        summaries=summaries, cache_file_hashes=files, teacher_cache_unchanged=True,
        new_training_updates=0, new_GPU_seconds=0, new_rollouts=0,
        scope='BF16 cached teacher labels only, RGB+2 versus current. Not student fitting, OOD invariance or control benefit.'))
    lines = ['# Theia真实标签的时间变化：CPU固定验证补测', '',
        '固定71个保留episodes/142窗口、两个相机全部纳入。只读已经由训练/验证生成并核验RGB身份的教师cache，本次没有重新解码RGB或运行教师；每份缓存teacher identity与文件前后SHA核对。', '',
        '| 相机 | 重复当前 cosine | 重复当前/零变化 MSE | 相对L2 | top20/196 patch变化能量 |',
        '|---|---|---|---|---|']
    for camera, values in summaries.items():
        lines.append(f"| {camera} | {values['repeat_current_cosine']['mean']:.6f} | {values['repeat_current_MSE']['mean']:.6f} | {values['relative_L2']['mean']:.4f} | {values['top20_of196_patches_temporal_energy_share']['mean']:.1%} |")
    lines += ['', '这是RGB+2的标签基准，不是学生验证cosine。零变化预测未来增量的MSE与重复当前预测未来特征的MSE在代数上相同，不计作两个独立结果。能量集中仅表示时间变化集中，未标注前景/背景，不能称为对象分割或OOD收益。缓存特征原为BF16，变化统计含该精度的影响。', '',
        '[全部284行](teacher_change/per_window_view.csv) · [原始统计与来源哈希](teacher_change/result.json)', '']
    (BASE / 'teacher_change_findings.md').write_text('\n'.join(lines))
    print(json.dumps(dict(status='completed', summaries=summaries)), flush=True)


if __name__ == '__main__':
    main()
