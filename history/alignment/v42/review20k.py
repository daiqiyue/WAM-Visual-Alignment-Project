"""CPU-only adequacy review of the real20k endpoint, independent of Plus outcomes."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import subprocess
from v33.common import now, sha, write
from .train import BASE, ARMS, MODES, plan


def main():
    parser = ArgumentParser(); parser.add_argument('--arm', required=True, choices=ARMS)
    args = parser.parse_args(); identity = plan()
    parent = BASE.parent / ('v37' if args.arm == 'scratch_baseline' else 'v38')
    proof_path = parent / 'endpoint_20000_verified.json'
    proof = json.loads(proof_path.read_text())
    assert proof['status'] == 'completed' and proof['target'] == 20000
    assert proof['optimizer_RNG_next_update_exact'] and proof['physical_inference_repeat_exact']
    assert proof['locked_equals_restore_tested_latest'] and proof['original_initialization_unchanged']
    assert sha(proof['checkpoint']) == proof['checkpoint_sha256']
    folder = Path(proof['checkpoint']).parent
    initialization = json.loads((folder / 'initialization.json').read_text())
    assert initialization['initial_action_and_bridge_sha256'] == identity['initial_action_and_bridge_sha256']
    assert initialization['mode'] == MODES[args.arm]
    jobs = json.loads((parent / 'jobs.json').read_text())
    roles = ['baseline20000', 'verify20000'] if args.arm == 'scratch_baseline' else ['theia20000', 'verify20000']
    ids = {str(jobs[k]) for k in roles}
    raw = subprocess.check_output(['sacct', '-j', ','.join(sorted(ids)), '-n', '-P',
        '--format=JobIDRaw,State,ExitCode,ElapsedRaw'], text=True, timeout=45)
    states = {p[0]: dict(state=p[1], exit_code=p[2], seconds=int(p[3]))
        for line in raw.splitlines() if (p := line.split('|'))[0] in ids}
    assert set(states) == ids and all(v['state'] == 'COMPLETED' and v['exit_code'] == '0:0' for v in states.values())
    points, full = [], {}
    for path in sorted(folder.glob('validation_*.json')):
        step = int(path.stem.split('_')[-1]); value = json.loads(path.read_text())
        assert value['windows'] == 142 and value['episodes'] == 71
        full[step] = value
        points.append(dict(step=step, action_FM=value['mean_action_loss'], auxiliary_cosine_loss=value.get('mean_alignment_loss'),
            source=str(path), source_sha256=sha(path)))
    assert set(full) == set(range(15000, 20001, 1000))
    first, last = full[15000], full[20000]
    assert [r['sample'] for r in first['samples']] == [r['sample'] for r in last['samples']]
    episodes = {}
    for a, b in zip(first['samples'], last['samples']):
        values = episodes.setdefault(a['sample'].split(':')[0], [[], []])
        values[0].append(a['action_loss']); values[1].append(b['action_loss'])
    assert len(episodes) == 71
    deltas = [sum(b)/len(b) - sum(a)/len(a) for a, b in episodes.values()]
    evidence = dict(status='completed_requires_agent_decision', utc=now(), arm=args.arm,
        training_plan_sha256=identity['identity_sha256'], source_endpoint_proof=str(proof_path),
        source_endpoint_proof_sha256=sha(proof_path), checkpoint=proof['checkpoint'], checkpoint_sha256=proof['checkpoint_sha256'],
        source_folder=str(folder), original_initialization=initialization, points=points,
        first15k_action_FM=first['mean_action_loss'], last20k_action_FM=last['mean_action_loss'],
        relative15k_to20k_percent=100*(last['mean_action_loss']/first['mean_action_loss']-1),
        lower_loss_episodes=sum(v < 0 for v in deltas), higher_loss_episodes=sum(v > 0 for v in deltas),
        train_episodes=proof['train_episodes'], train_windows=proof['train_windows'],
        validation_episodes=71, validation_windows=142, scheduler=states, CPU_job=os.environ['SLURM_JOB_ID'],
        read_Plus_outcomes=False, new_updates=0, new_rollouts=0,
        uncertainty='No proof of convergence from loss decrease; all six measured points retained. No success-rate inference.')
    path = BASE / f'{args.arm}_review20k.json'; assert not path.exists(); write(path, evidence)
    text = [f'# {args.arm}：20k真实训练充分性检查', '',
        f"15k→20k固定142窗actionFM：{first['mean_action_loss']:.6f} → {last['mean_action_loss']:.6f}（{evidence['relative15k_to20k_percent']:+.2f}%）。",
        f"71个episodes中{evidence['lower_loss_episodes']}个下降、{evidence['higher_loss_episodes']}个上升。", '',
        '| 更新次数 | Action FM | 辅助cosine loss |', '|---|---:|---:|']
    for point in points:
        aux = f"{point['auxiliary_cosine_loss']:.6f}" if point['auxiliary_cosine_loss'] is not None else 'unavailable / no teacher'
        text.append(f"| {point['step']} | {point['action_FM']:.6f} | {aux} |")
    text += ['', '只读取clean训练/验证证据；未读取新Plus成功率。不据此宣称收敛或控制收益。是否继续须代理审阅，续训仅改变预算与无随机性的保存/验证频率。', '']
    (BASE / f'{args.arm}_review20k.md').write_text('\n'.join(text))


if __name__ == '__main__':
    main()
