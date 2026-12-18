"""Record one verified wait on the original job; never submit or restart jobs."""
import datetime
import hashlib
import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[3]
HERE = ROOT / 'alignment/v30'
JOBS = ['6957373', '6957374', '6957376', '6957378', '6957479', '6957803']


def main():
    now = datetime.datetime.now(datetime.timezone.utc)
    stamp = now.strftime('%Y%m%dT%H%M%SZ')
    raw = subprocess.check_output([
        'sacct', '-n', '-P', '-j', ','.join(JOBS),
        '--format=JobID,State,ElapsedRaw,ExitCode'], text=True, timeout=30)
    jobs = {}
    for line in raw.splitlines():
        row = line.split('|')
        if row[0] in JOBS:
            jobs[row[0]] = dict(state=row[1], elapsed_seconds=int(row[2]), exit_code=row[3])
    assert set(jobs) == set(JOBS)
    out = HERE / 'outputs/sampled_action5000_attempt0/sampled_visual_gradient_route/seed0'
    # A concurrently written final line is not a complete recorded update yet.
    updates = [json.loads(line) for line in (out / 'updates.jsonl').read_text().splitlines(keepends=True)
               if line.strip() and line.endswith('\n')]
    assert [r['step'] for r in updates] == list(range(1, len(updates) + 1))
    if jobs[JOBS[0]]['state'] != 'RUNNING':
        print(json.dumps(dict(state='inspect_original_job_and_full_admission_before_any_action',
                              jobs=jobs, actual_logged_updates=len(updates),
                              training_restarted=False, new_GPU_jobs=0)))
        return
    state_path = HERE / 'current_state.json'
    old_text = state_path.read_text()
    state = json.loads(old_text)
    receipt = dict(
        checked_UTC=now.isoformat(), classification='verified_wait_specific_live_training_GPU',
        previous_goal_turn_classification=state['current_goal_turn_classification'],
        jobs=jobs, actual_logged_updates=len(updates),
        measured_validation_steps=state['full']['measured_validation_steps'],
        new_GPU_jobs=0, new_rollouts=0, new_success_rate=None,
        training_restarted=False, configuration_changed=False, goal_achieved=False,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        next_action='Continue same original GPU6957373 to5000 and inspect full CPU6957374. Existing40/142/curves/video dependencies are submitted; do not duplicate.')
    path = HERE / 'evidence' / f'verified_wait_full5000_{stamp}.json'
    with path.open('x') as stream:
        json.dump(receipt, stream, indent=2)
        stream.write('\n')
    history = HERE / 'evidence/state_history'
    history.mkdir(exist_ok=True)
    with (history / f'before_verified_full_wait_{stamp}.json').open('x') as stream:
        stream.write(old_text)
    state.update(
        checked_UTC=now.isoformat(), actual_training_updates=len(updates),
        previous_goal_turn_classification=state['current_goal_turn_classification'],
        current_goal_turn_classification='verified_wait_live_original_GPU6957373_toward5000_and_CPU6957374',
        last_verified_wait=str(path.relative_to(ROOT)), next_action=receipt['next_action'])
    state['full'].update(
        actual_logged_updates=len(updates), allocated_seconds_at_check=jobs[JOBS[0]]['elapsed_seconds'],
        latest_loss_fields={k: updates[-1][k] for k in [
            'step', 'action_loss', 'sampled_action_alignment_loss', 'video_loss', 'alignment_weight']})
    state_path.write_text(json.dumps(state, indent=2) + '\n')
    for relative in ['RUN_PLAN.yaml', 'alignment/v30/RUN_PLAN.yaml']:
        target = ROOT / relative
        plan = json.loads(target.read_text())
        plan.update(checked_UTC=now.isoformat(), current_goal_turn_classification=state['current_goal_turn_classification'],
                    last_verified_wait=state['last_verified_wait'])
        plan['actual_optimizer_updates']['independent_full'] = len(updates)
        target.write_text(json.dumps(plan, indent=2) + '\n')
    notice = (f"UTC {now.isoformat()}：verified wait。原GPU6957373实际RUNNING、日志{len(updates)}/5000；"
              '原全量终审6957374及40开发/142验证/曲线/录像依赖仍需实际完成，不重复提交。'
              '3500实测与两图审阅已完成，新成功率为空；目标active未达。'
              '入口：[真实状态](/path/to/Conv_AI/alignment/v30/current_state.json)。以下保留历史快照。\n\n')
    for relative in ['STATUS.md', 'alignment/v30/STATUS.md']:
        target = ROOT / relative
        target.write_text(notice + target.read_text())
    print(json.dumps(dict(receipt=str(path), actual_updates=len(updates), jobs=jobs,
                          new_GPU_jobs=0, new_rollouts=0), ensure_ascii=False))


if __name__ == '__main__':
    main()
