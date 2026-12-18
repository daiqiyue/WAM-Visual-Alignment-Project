"""Prelocked endpoints, cached labels, native same-noise H8 readout; zero updates."""
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from v6.checkpoint import load
from v6.data import Windows
from v6.runtime import Runtime
from v33.common import ROOT, allocation, digest, now, sha, write
from v34 import safe_storage

BASE = ROOT / 'alignment/v38'


@torch.no_grad()
def main():
    allocation()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    plan = json.loads((BASE / 'readout_splits_plan.json').read_text())
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    for path, expected in plan['sources'].items():
        assert sha(ROOT / path) == expected, path
    safe_storage.BASE = BASE
    safe_storage.storage_check(1_000_000)
    proof = json.loads((BASE / 'endpoint_5000_verified.json').read_text())
    assert proof['status'] == 'completed' and proof['target'] == 5000
    assert proof['plan_sha256'] == plan['training_plan_sha256']
    files = json.loads((ROOT / 'alignment/v39/teacher_change/result.json').read_text())['cache_file_hashes']
    cache_hashes = {item['path']: item['sha256'] for item in files}
    dataset = Windows('validation')
    assert len(dataset.episodes) == 71
    folder = BASE / 'readout_splits'
    folder.mkdir(exist_ok=False)
    runtime = Runtime(folder / 'runtime', 'agra_theia', 0, inference=True)
    assert runtime.teacher is None, 'No label teacher executes in the policy path'
    rows, references, checkpoints = [], [], []
    for endpoint in plan['endpoints']:
        step = endpoint['step']
        path = Path(endpoint['checkpoint'])
        expected_sha = endpoint['sha256'] if step == 500 else proof['checkpoint_sha256']
        assert sha(path) == expected_sha
        payload = load(path, runtime)
        assert payload['step'] == step
        del payload
        runtime.model.eval()
        aggregate = []
        for index, sample in enumerate(plan['samples']):
            item = dataset.get(index)
            assert item['key'] == sample['sample']
            assert bool(item['future_valid'][0])
            # This function receives only current RGB/state/instruction. Labels
            # are loaded after the video pass and cannot be video/action inputs.
            features, _ = runtime.action_conditioning_pass(item['current'], 900 + index)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                prediction = runtime.model.alignment_projector(features[8])
            pred = prediction.float().reshape(2, 14, 28, 768)
            targets = []
            for offset in [0, 2]:
                views = []
                for view in [0, 1]:
                    label = Path(plan['cache']) / f"validation_e{sample['episode']}_f{sample['frame']+offset}_v{view}.pt"
                    assert sha(label) == cache_hashes[str(label)]
                    cached = torch.load(label, map_location='cpu', weights_only=False)
                    assert cached['teacher_identity'] == plan['teacher_identity']
                    views.append(cached['feature'].cuda().float())
                targets.append(views)
            for view, camera in enumerate(['external', 'wrist']):
                true_current, true_future = targets[0][view], targets[1][view]
                current = pred[0, :, view * 14:(view + 1) * 14]
                future = pred[1, :, view * 14:(view + 1) * 14]
                for time, student, teacher in [('current', current, true_current), ('future', future, true_future)]:
                    cosine = float(F.cosine_similarity(student, teacher, dim=-1).mean())
                    aggregate.append(1 - cosine)
                    rows.append(dict(step=step, sample=item['key'], task=item['task_index'], episode=sample['episode'],
                        camera=camera, time=time, cosine=cosine, MSE=float((student - teacher).square().mean()),
                        student_RMS=float(student.square().mean().sqrt()), teacher_RMS=float(teacher.square().mean().sqrt())))
                references.append(dict(step=step, sample=item['key'], episode=sample['episode'], camera=camera,
                    teacher_repeat_current_cosine=float(F.cosine_similarity(true_current, true_future, dim=-1).mean()),
                    student_repeat_current_cosine_to_true_future=float(F.cosine_similarity(current, true_future, dim=-1).mean()),
                    student_future_cosine_to_true_future=float(F.cosine_similarity(future, true_future, dim=-1).mean()),
                    student_future_current_cosine=float(F.cosine_similarity(future, current, dim=-1).mean())))
            del features, prediction, pred, targets
        measured = float(np.mean(aggregate))
        validation = Path(endpoint['validation'])
        saved = json.loads(validation.read_text())
        assert saved['windows'] == 142 and saved['episodes'] == 71
        assert abs(saved['mean_alignment_loss'] - measured) < 1e-6, (step, measured, saved['mean_alignment_loss'])
        assert sha(path) == expected_sha
        assert all(p.grad is None for p in runtime.model.parameters())
        checkpoints.append(dict(step=step, sha256=expected_sha, mean_cosine_loss=measured,
            saved_validation_alignment_loss=saved['mean_alignment_loss'], saved_validation_sha256=sha(validation)))
        print(json.dumps(checkpoints[-1]), flush=True)
    for name, values in [('per_window_view_time.csv', rows), ('repeat_current_references.csv', references)]:
        with (folder / name).open('w') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(values[0]))
            writer.writeheader(); writer.writerows(values)
    summary = []
    for endpoint in plan['endpoints']:
        for camera in ['external', 'wrist']:
            for time in ['current', 'future']:
                group = [r for r in rows if r['step'] == endpoint['step'] and r['camera'] == camera and r['time'] == time]
                assert len(group) == 142
                summary.append(dict(step=endpoint['step'], camera=camera, time=time,
                    mean_cosine=float(np.mean([r['cosine'] for r in group])),
                    mean_MSE=float(np.mean([r['MSE'] for r in group]))))
    write(folder / 'result.json', dict(status='completed', utc=now(), job=os.environ['SLURM_JOB_ID'],
        plan_sha256=plan['identity_sha256'], checkpoints=checkpoints, split_metrics=summary,
        windows_per_endpoint=142, heldout_episodes=71, new_optimizer_updates=0, new_rollouts=0,
        label_teacher_absent_from_runtime=True, all_prespecified_checkpoints_and_windows_retained=True,
        no_control_gain_claim=True))
    lines = ['# Theia H8读出：时间/相机拆分', '',
        '只读预先固定的500/5000 checkpoint，相同71 episodes/142窗口、相同900+i噪声和原视频动作条件前向。0训练更新/0rollout。所有点保留，拆分均值精确复现已有总cosine loss（容差1e-6）。', '',
        '| 步数 | 相机 | 时间 | cosine | MSE |', '|---|---|---|---|---|']
    for r in summary:
        lines.append(f"| {r['step']} | {r['camera']} | {r['time']} | {r['mean_cosine']:.6f} | {r['mean_MSE']:.6f} |")
    lines += ['', '真实未来只用于事后计算指标，没有进入视频或动作输入。重复当前教师与重复学生当前读出的参照分别保存，不能混称同一个基线；各指标均不代表闭环控制收益。', '',
        '[全部逐窗/视角/时间](readout_splits/per_window_view_time.csv) · [重复当前参照](readout_splits/repeat_current_references.csv) · [端点和一致性证据](readout_splits/result.json)', '']
    (BASE / 'readout_splits_findings.md').write_text('\n'.join(lines))


if __name__ == '__main__':
    main()
