"""Bounded recovery for observed zero-action pairing failures on node 01010."""
import json
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np

from v33.common import ROOT, SHARED, now, sha, write

KNOWN_NODE = 'compute-node'


def qualify(base, failure, scheduler, assets):
    """Return evidence only for the specific observed infrastructure failure."""
    key, job = failure['key'], failure['job']
    if not key.startswith('eval_') or scheduler != dict(state='FAILED', exit_code='1:0', node=KNOWN_NODE):
        return None
    arm, shard = key[len('eval_'):].rsplit('_', 1)
    if not shard.isdigit() or int(shard) not in range(7):
        return None
    path = base / 'evaluation' / arm / f'shard{shard}'
    if not (path / 'status.json').exists():
        return None
    status = json.loads((path / 'status.json').read_text())
    match = re.search(r"AssertionError: \('Different paired initial state/input', '([^']+)'\)", status.get('error', ''))
    if status.get('status') != 'infrastructure_error' or status.get('completed_trials') != 0 or status.get('results') or match is None:
        return None
    plan = json.loads((base / 'training_plan.json').read_text())
    model = json.loads((base / 'evaluation_models.json').read_text())['models'][arm]
    if (status.get('plan_sha256') != plan['identity_sha256']
            or status.get('checkpoint_sha256') != model['sha256'] or str(status.get('job_id')) != str(job)):
        return None
    case = next((case for case in plan['evaluation']['cases'][20 * int(shard):20 * (int(shard) + 1)]
                 if case['case_id'] == match.group(1)), None)
    if case is None:
        return None
    trial = assets / 'rollouts' / arm / case['suite'] / case['case_id']
    if not all((trial / name).exists() for name in ['metadata.json', 'actions.npy', 'raw_initial_state_guard.json']):
        return None
    metadata = json.loads((trial / 'metadata.json').read_text())
    trace = trial / 'action_trace.jsonl'
    if (metadata.get('steps') != 0 or metadata.get('success') is not None
            or metadata.get('termination_reason') != 'exception'
            or np.load(trial / 'actions.npy', allow_pickle=False).size != 0
            or trace.exists() and trace.read_bytes().strip()
            or not json.loads((trial / 'raw_initial_state_guard.json').read_text()).get('passed')):
        return None
    return dict(runtime=path, trial=trial, arm=arm, shard=int(shard), case_id=case['case_id'],
                checkpoint_sha256=model['sha256'], protocol_sha256=plan['identity_sha256'])


def recover(base, failure, *, scheduler=None, assets=None):
    base = Path(base)
    if assets is None:
        name = ('v34_action_sensitive_alignment' if base.name == 'v34'
                else 'v35_action_prioritized_alignment')
        assets = SHARED / 'assets/cosmos_visual_alignment' / name
    if scheduler is None:
        raw = subprocess.check_output(['sacct', '-j', str(failure['job']), '-n', '-P',
                                      '--format=JobIDRaw,State,ExitCode,NodeList'], text=True)
        rows = [line.split('|') for line in raw.splitlines() if line.split('|')[0] == str(failure['job'])]
        if len(rows) != 1:
            return False
        scheduler = dict(state=rows[0][1], exit_code=rows[0][2], node=rows[0][3])
    evidence = qualify(base, failure, scheduler, Path(assets))
    if evidence is None:
        return False
    jobs = json.loads((base / 'jobs.json').read_text())
    if jobs.get(failure['key']) != failure['job']:
        return False
    if any(row.get('key') == failure['key'] and row.get('automatic_pairing_recovery')
           for row in jobs.get('failed_attempts', [])):
        return False
    out = base / 'failures/paired_input_node_01010' / str(failure['job'])
    if out.exists():
        return False
    out.mkdir(parents=True)
    record = dict(utc=now(), status='preserving', **failure, scheduler=scheduler,
        valid_rollouts=0, policy_actions=0, checkpoint_sha256=evidence['checkpoint_sha256'],
        protocol_sha256=evidence['protocol_sha256'], exact_guard_retained=True,
        scope='one automatic retry per shard, only zero-action guard failures on known node',
        source_sha256=sha(__file__))
    write(out / 'recovery.json', record)
    shutil.copyfile(base / 'jobs.json', out / 'jobs_before.json')
    shutil.copyfile(__file__, out / 'pairing_recovery.py')
    log = base / 'logs' / f'job-{failure["job"]}.log'
    if log.exists():
        shutil.copyfile(log, out / log.name)
    # No completed trial is moved or rerun: qualification requires zero valid rows/actions.
    preserved_trial = evidence['trial'].with_name(evidence['trial'].name + f'_infrastructure_job{failure["job"]}')
    assert not preserved_trial.exists()
    evidence['trial'].rename(preserved_trial)
    evidence['runtime'].rename(out / 'evaluation')
    jobs.setdefault('failed_attempts', []).append(dict(failure, state='FAILED', exit_code='1:0',
        automatic_pairing_recovery=True, preserved_output=str(out / 'evaluation'),
        preserved_trial=str(preserved_trial), valid_rollouts=0, policy_actions=0))
    del jobs[failure['key']]
    write(base / 'jobs.json', jobs)
    record.update(status='preserved_for_resubmission', preserved_trial=str(preserved_trial))
    write(out / 'recovery.json', record)
    print(json.dumps(dict(known_preaction_recovery=True, job=failure['job'], key=failure['key'])), flush=True)
    return True
