"""Validate terminal failures and lock CPU-checked restore sources before retry."""
import json
import os
from pathlib import Path
import subprocess
import torch
from v6.checkpoint import source_identity
from v6.data import Windows
from v6.storage import checkpoint_destination, link_checkpoint
from .common import BASE, ASSETS, load_plan, now, sha, storage_check, write
from .execution import complete_lines

FAILED = {'patch': 6992885, 'relation': 6992889, 'cross_view': 6992893, 'weighted': 6993117}


def finite(value):
    if isinstance(value, torch.Tensor):
        return bool(torch.isfinite(value).all())
    if isinstance(value, dict):
        return all(finite(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return all(finite(item) for item in value)
    return True


def main():
    plan = load_plan('training_plan.json')
    path = BASE / 'execution_manifest.json'
    assert not path.exists(), 'Recovery already prepared'
    torch.set_num_threads(2)
    storage_check(1_000_000_000)
    raw = subprocess.check_output(['sacct', '-j', ','.join(map(str, FAILED.values())), '-n', '-P',
        '--format=JobIDRaw,State,ElapsedRaw,ExitCode,NodeList'], text=True)
    scheduler = {line.split('|')[0]: line.split('|')[1:5] for line in raw.splitlines()}
    evidence = BASE / 'failures/node_011_28_20261112'
    evidence.mkdir(parents=True, exist_ok=False)
    (evidence / 'sacct.txt').write_text(raw)
    result = dict(utc=now(), plan_sha256=plan['identity_sha256'], recoveries={},
        excluded_node='compute-node', root_cause='unconfirmed; four SIGBUS failures on the same node')
    data = Windows('train')
    for arm, job in FAILED.items():
        state, seconds, exit_code, node = scheduler[str(job)]
        assert state == 'FAILED' and exit_code == '135:0' and node == result['excluded_node']
        output = BASE / 'outputs' / f'{arm}_full_to05000_attempt0/warm_theia/seed0'
        log = BASE / 'logs' / f'job-{job}.log'
        assert 'Bus error' in log.read_text()
        checkpoint = output / 'latest.pt'
        payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
        assert payload['sources'] == source_identity() and finite(payload)
        assert payload['initialization'] == json.loads((output / 'initialization.json').read_text())
        expected_step = 250 if arm == 'weighted' else 2750
        assert payload['step'] == expected_step
        assert len(payload['optimizer']['state']) == len(payload['parameters']) > 0
        assert set(payload['rng']) == {'python', 'numpy', 'torch', 'cuda'}
        specs = [data.spec(index) for index in range(expected_step)]
        windows = {f"episode{item['episode_index']}:frame{item['frame']}" for item in specs}
        assert set(payload['coverage']['windows']) == windows
        assert set(payload['coverage']['episodes']) == {item['episode_index'] for item in specs}
        base = BASE / 'recoveries' / f'{arm}_job{job}'
        base.mkdir(parents=True, exist_ok=False)
        (base / 'outputs').mkdir()
        (base / f'admission_{arm}.json').symlink_to(BASE / f'admission_{arm}.json')
        (base / 'probe').symlink_to(BASE / 'probe', target_is_directory=True)
        (base / 'outputs' / f'{arm}_smoke_attempt0').symlink_to(BASE / 'outputs' / f'{arm}_smoke_attempt0', target_is_directory=True)
        locked = base / f'restore_step_{expected_step:05d}.pt'
        target = checkpoint_destination(locked)
        assert not target.exists()
        os.link(checkpoint.resolve(), target)
        link_checkpoint(locked, target)
        assert sha(locked) == sha(checkpoint)
        rows = complete_lines(output / 'updates.jsonl')
        entry = dict(arm=arm, base=str(base), assets=str(ASSETS / 'recoveries' / base.name),
            stop=5000, failed_job=job, failed_output=str(output), restore_step=expected_step,
            restore_checkpoint=str(locked), checkpoint_sha256=sha(locked),
            failed_last_logged_step=rows[-1]['step'],
            replay_steps=[row['step'] for row in rows if row['step'] > expected_step],
            plan_sha256=plan['identity_sha256'], failed_state=state, exit_code=exit_code,
            node=node, allocated_seconds=int(seconds),
            hashes={str(item): sha(item) for item in [log, output / 'updates.jsonl', output / 'status.json', output / 'initialization.json']},
            cpu_checks=dict(parameters_and_optimizer_finite=True, source_identity_exact=True,
                initialization_exact=True, clean_sampler_coverage_exact=True, rng_present=True))
        write(base / 'recovery_contract.json', entry)
        result['recoveries'][arm] = entry
        print(json.dumps(dict(arm=arm, checkpoint_step=expected_step, replay_updates=len(entry['replay_steps']))), flush=True)
    write(path, result)
    write(evidence / 'summary.json', result)


if __name__ == '__main__':
    main()
