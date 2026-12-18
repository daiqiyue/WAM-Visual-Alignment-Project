"""CPU-only report of already-computed validation points; no model execution."""
from pathlib import Path
import json
import statistics
from v33.common import ROOT, sha, now, write

BASE = ROOT / 'alignment/v45'
main = BASE / 'outputs/motion_full5000_attempt0/warm_theia/seed0'
reference = ROOT / 'alignment/v10/outputs/H17_full2000_attempt0/warm_theia/seed0'
source_hashes = {}; points = []
for step in [0, 1000, 2000]:
    paths = [main / f'validation_{step:05d}.json', reference / f'validation_{step:05d}.json']
    data = [json.loads(path.read_text()) for path in paths]
    for path in paths: source_hashes[str(path.relative_to(ROOT))] = sha(path)
    arms = [{row['sample']: row for row in item['samples']} for item in data]
    assert all(len(rows) == len(item['samples']) for rows, item in zip(arms, data))
    keys = sorted(arms[1]); assert len(keys) == 20 and set(keys) <= arms[0].keys()
    assert all(arms[0][key]['task_index'] == arms[1][key]['task_index'] for key in keys)
    motion = statistics.mean(arms[0][key]['action_loss'] for key in keys)
    control = statistics.mean(arms[1][key]['action_loss'] for key in keys)
    points.append(dict(step=step, full142_motion_action_FM=data[0]['mean_action_loss'],
        full142_motion_uniform_teacher_loss=data[0]['mean_uniform_alignment_loss'],
        paired20_windows=20, paired_episodes=10,
        paired_motion_action_FM=motion, paired_uniform_control_action_FM=control,
        paired_action_relative_percent=100*(motion/control-1),
        paired_motion_uniform_teacher_loss=statistics.mean(arms[0][key]['uniform_alignment_loss'] for key in keys),
        paired_control_teacher_loss=statistics.mean(arms[1][key]['alignment_loss'] for key in keys)))
result = dict(status='completed_CPU_existing_logs_only', utc=now(), points=points, source_sha256=source_hashes,
    main_training_completed=False, new_training_updates=0, new_policy_rollouts=0,
    interpretation='All existing 0/1000/2000 points retained. Old reference has20windows, not142; paired20 comparisons separate. Different weighted losses are not ranked. No control/robustness gain inferred. Fixed20k plan unchanged.',
    source_script_sha256=sha(__file__))
target = BASE / 'early2000_paired_review.json'; assert not target.exists(); write(target,result)
lines=['# 运动权重主训练：已有0/1000/2000验证点（CPU整理）','',
    '主模型尚未完成20k，没有新闭环成绩。旧均匀Theia参考只有20个验证窗口；先按sample精确匹配，不能把它与新142窗均值直接排名。全部三个已存在的点均保留，不据此临时改配置。','',
    '| 步数 | motion全142窗动作FM | 同20窗motion动作FM | 同20窗均匀Theia动作FM | 相对变化 |',
    '|---|---:|---:|---:|---:|']
for p in points:
    lines.append(f"|{p['step']}|{p['full142_motion_action_FM']:.8f}|{p['paired_motion_action_FM']:.8f}|{p['paired_uniform_control_action_FM']:.8f}|{p['paired_action_relative_percent']:+.3f}%|")
lines += ['', '正值表示motion动作FM较高。辅助目标读出进展和动作拟合均不能直接推出OOD成功率。逐点共同teacher loss、原始日志哈希见[机器可读结果](early2000_paired_review.json)。本次0 GPU、0更新、0 rollout。']
(BASE/'early2000_findings.md').write_text('\n'.join(lines)+'\n')
print(json.dumps(points,indent=2))
