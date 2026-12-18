"""Preserve an additional failed attempt and extend its checkpoint lineage."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import subprocess
import torch
from v6.checkpoint import source_identity
from v6.data import Windows
from v6.storage import checkpoint_destination, link_checkpoint
from .common import ASSETS, BASE, load_plan, now, sha, write
from .execution import complete_lines, manifest, output_path, read_status, segment_sources
from .prepare_recovery import finite
from .safe_storage import storage_check


def main():
    parser = ArgumentParser()
    parser.add_argument('--arm', required=True)
    parser.add_argument('--stop', required=True, type=int)
    parser.add_argument('--failed-job', required=True, type=int)
    args = parser.parse_args()
    plan = load_plan('training_plan.json')
    current = manifest()
    jobs = json.loads((BASE / 'jobs.json').read_text())
    assert jobs[f'{args.arm}_to{args.stop}'] == args.failed_job
    raw = subprocess.check_output(['sacct', '-j', str(args.failed_job), '-n', '-P',
        '--format=JobIDRaw,State,ElapsedRaw,ExitCode,NodeList'], text=True)
    fields = next(line.split('|') for line in raw.splitlines() if line.split('|')[0] == str(args.failed_job))
    _, state, seconds, exit_code, node = fields[:5]
    assert state == 'FAILED'
    failed = output_path(args.arm, args.stop)
    status = read_status(failed / 'status.json')
    log = BASE / 'logs' / f'job-{args.failed_job}.log'
    assert 'du: cannot access' in log.read_text() and 'No such file or directory' in log.read_text()
    assert '.partial' in log.read_text() and 'subprocess.CalledProcessError' in status['error']
    torch.set_num_threads(2)
    checkpoint = failed / 'latest.pt'
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    assert payload['sources'] == source_identity() and finite(payload)
    assert payload['initialization'] == json.loads((failed / 'initialization.json').read_text())
    assert len(payload['optimizer']['state']) == len(payload['parameters']) > 0
    assert set(payload['rng']) == {'python', 'numpy', 'torch', 'cuda'}
    step = payload['step']
    assert step < args.stop
    data = Windows('train')
    specs = [data.spec(index) for index in range(step)]
    assert set(payload['coverage']['windows']) == {f"episode{item['episode_index']}:frame{item['frame']}" for item in specs}
    assert set(payload['coverage']['episodes']) == {item['episode_index'] for item in specs}
    storage_check(500_000_000)
    base = BASE / 'recoveries' / f'{args.arm}_job{args.failed_job}'
    base.mkdir(parents=True, exist_ok=False)
    (base / 'outputs').mkdir()
    (base / f'admission_{args.arm}.json').symlink_to(BASE / f'admission_{args.arm}.json')
    (base / 'probe').symlink_to(BASE / 'probe', target_is_directory=True)
    (base / 'outputs' / f'{args.arm}_smoke_attempt0').symlink_to(BASE / 'outputs' / f'{args.arm}_smoke_attempt0', target_is_directory=True)
    completed = {}
    for stop in range(5000, args.stop, 5000):
        output = output_path(args.arm, stop)
        assert read_status(output / 'status.json')['status'] == 'completed'
        (base / 'outputs' / output.parent.parent.name).symlink_to(output.parent.parent, target_is_directory=True)
        completed[str(stop)] = [dict(output=str(path), through_step=limit) for path, limit in segment_sources(args.arm, stop)]
    prefix = [dict(output=str(path), through_step=min(limit, step)) for path, limit in segment_sources(args.arm, args.stop)]
    locked = base / f'restore_step_{step:05d}.pt'
    target = checkpoint_destination(locked)
    assert not target.exists()
    os.link(checkpoint.resolve(), target)
    link_checkpoint(locked, target)
    assert sha(locked) == sha(checkpoint)
    rows = complete_lines(failed / 'updates.jsonl')
    entry = dict(arm=args.arm, base=str(base), assets=str(ASSETS / 'recoveries' / base.name),
        stop=args.stop, failed_job=args.failed_job, failed_output=str(failed), restore_step=step,
        restore_checkpoint=str(locked), checkpoint_sha256=sha(locked),
        failed_last_logged_step=rows[-1]['step'], replay_steps=[row['step'] for row in rows if row['step'] > step],
        plan_sha256=plan['identity_sha256'], failed_state=state, exit_code=exit_code, node=node,
        allocated_seconds=int(seconds), prefix_sources=prefix, completed_segment_sources=completed,
        cause='Capacity scan encountered an atomically renamed temporary teacher cache file',
        repair='safe_run installs bounded full-scan retries; partial du output is never accepted',
        hashes={str(path): sha(path) for path in [log, failed / 'updates.jsonl', failed / 'status.json', failed / 'initialization.json']},
        cpu_checks=dict(parameters_and_optimizer_finite=True, source_identity_exact=True,
            initialization_exact=True, clean_sampler_coverage_exact=True, rng_present=True))
    (base / 'scheduler_failure.txt').write_text(raw)
    write(base / 'recovery_contract.json', entry)
    write(base / 'previous_execution_manifest.json', current)
    if args.arm in current['recoveries']:
        current.setdefault('recovery_history', []).append(current['recoveries'][args.arm])
    current['recoveries'][args.arm] = entry
    current['updated_utc'] = now()
    write(BASE / 'execution_manifest.json', current)
    print(json.dumps(dict(arm=args.arm, checkpoint_step=step, replay_updates=len(entry['replay_steps']))))


if __name__ == '__main__':
    main()
