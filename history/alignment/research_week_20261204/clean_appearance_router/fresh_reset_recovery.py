"""Recover orphaned pairs on one reproducible natural reset, keeping the old attempts."""

from argparse import ArgumentParser
from collections import defaultdict
import fcntl
from pathlib import Path
from unittest.mock import patch

import torch

from . import fresh_panel_plan as original
from . import fresh_panel_report, fresh_panel_run as runtime, fresh_runtime_amendment as amendment
from .fresh_start_probe import ANCHORS, REPEATS
from research_week_20261204.scene_retrieval_alignment import full_panel as panel


HERE = original.HERE
RECOVERY = HERE / 'fresh_panel_reset_recovery'
PLAN = HERE / 'fresh_reset_recovery_lock.json'
PROBES = (7583381, 7583449, 7583450)
PHYSICS_AUDIT = HERE / 'fresh_reset_physics_audit.json'


def lock():
    assert not PLAN.exists()
    original_plan = original.checked_lock()
    amendment.check_amendment()
    physics = panel.read(PHYSICS_AUDIT)
    assert not physics['new_rollouts'] and physics['plan'] == panel.sha(original.LOCK)
    by_case = defaultdict(list)
    sources = {str(p): panel.sha(p) for p in (Path(__file__), PHYSICS_AUDIT,
              HERE / 'FRESH_RESET_RECOVERY.sbatch', HERE / 'fresh_start_probe.py',
              HERE / 'fresh_start_probe_7583381/fresh_start_probe.py')}
    for job in PROBES:
        path = HERE / f'fresh_start_probe_{job}' / 'verified.json'
        receipt = panel.read(path)
        assert receipt['policy_actions_sent'] == receipt['scored_rollouts'] == 0
        assert receipt['plan'] == physics['plan'] and receipt['renderer'] == original_plan['renderer']
        probe_source = HERE / 'fresh_start_probe.py' if job != PROBES[0] else path.with_name('fresh_start_probe.py')
        assert receipt['source'] == sources[str(probe_source)]
        sources[str(path)] = panel.sha(path)
        for row in receipt['attempts']:
            by_case[row['case']].append((receipt['job']['NodeList'], row['attempts']))
    cases = {case['case_id']: case for case in original_plan['cases']}
    selected = {}
    for cid, rows in by_case.items():
        existing = original.verified_arms(cases[cid])
        if set(existing) != {'native'}:
            # Retain any existing exact pair or complete triplet on the original route.
            continue
        assert existing['native']['job'] == ANCHORS[cid]
        assert any(row['case'] == cid and row['no_policy_action_sent'] and row['warm_bytes_match']
                   for row in physics['rows'])
        if any(sample.get('exact_match') for _, attempts in rows for sample in attempts):
            # Continue using the archived native anchor on a node that reproduced it.
            continue
        for node, attempts in rows:
            if len(attempts) != REPEATS or any(a['status'] != 'captured_before_action' for a in attempts):
                continue
            starts = [{key: sample[key] for key in ('observation', 'physics', 'raw')} for sample in attempts]
            start = starts[0]
            if any(value != start for value in starts[1:]):
                continue
            anchor = existing['native']['first']
            assert start['physics'] == anchor['physics'] and start['raw'] == anchor['raw']
            for field in ('proprio_sha256', 'instruction'):
                assert start['observation'][field] == anchor['observation'][field]
            old_path = HERE / f'fresh_panel_run_{ANCHORS[cid]}' / cid / 'native' / 'verified.json'
            sources[str(old_path)] = panel.sha(old_path)
            selected[cid] = dict(node=node, expected=start, archived_anchor=str(old_path),
                                 task=cases[cid]['task_index'])
            break
    assert selected, 'No unchanged physics with a reproducible alternative camera pair'
    panel.write(PLAN, dict(plan=physics['plan'], amendment=panel.sha(amendment.AMENDMENT),
                           cases=selected, sources=sources, criteria='No probe matches the archived anchor. '
                           'First node in registered probe order with three identical complete observations '
                           'before any action. All three arms rerun with that exact natural observation. '
                           'A complete original exact triplet always takes priority.'))
    print('Locked recovery starts', sorted(selected), panel.sha(PLAN), flush=True)


def checked_recovery():
    plan = panel.read(PLAN)
    assert plan['plan'] == panel.sha(original.LOCK) and plan['amendment'] == panel.sha(amendment.AMENDMENT)
    assert all(panel.sha(Path(p)) == digest for p, digest in plan['sources'].items())
    return plan


def replacement(case, plan):
    cid = case['case_id']
    with patch.object(original, 'HERE', RECOVERY):
        rows = original.verified_arms(case)
    assert all(row['first'] == plan['cases'][cid]['expected'] for row in rows.values())
    for row in rows.values():
        directory = RECOVERY / f"fresh_panel_run_{row['job']}"
        trace = panel.read(directory / 'recovery_execution.json')
        assert trace['recovery'] == panel.sha(PLAN) and cid in trace['cases']
        assert trace['node'] == plan['cases'][cid]['node'] and trace['banks'] == list(range(10))
    return rows


@torch.no_grad()
def run():
    plan = checked_recovery()
    checked = original.checked_lock()
    amendment.check_amendment()
    allocation = runtime.old.live_allocation()
    assert runtime.old.checked_renderer(runtime.old.CONTRACT)['identity_sha256'] == checked['renderer']
    node = allocation['NodeList']
    RECOVERY.mkdir(exist_ok=True)
    with (RECOVERY / f'{node}.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cases = [c for c in checked['cases'] if c['case_id'] in plan['cases']
                 and plan['cases'][c['case_id']]['node'] == node]
        assert cases
        pending = [c for c in cases if len(original.verified_arms(c)) < 3 and len(replacement(c, plan)) < 3]
        if not pending:
            return
        out = RECOVERY / f"fresh_panel_run_{allocation['JobId']}"
        out.mkdir()

        class LockedResetPolicy(runtime.FreshPolicy):
            def __init__(self, ext, coeff, cameras, banks, names):
                for task in sorted(set(range(10)) - set(banks)):
                    split, banks[task] = runtime.old.load(task)
                    assert split['names'] == [model['name'] for model in coeff[str(task)]]
                super().__init__(ext, coeff, cameras, banks, names)

            def action(self, current, seed):
                if self.calls == 0:
                    start = plan['cases'][self.case['case_id']]['expected']
                    assert self.expected_start is None or self.expected_start == start
                    self.expected_start = start
                return super().action(current, seed)

        panel.write(out / 'recovery_execution.json', dict(recovery=panel.sha(PLAN), job=allocation['JobId'],
                    node=node, cases=[c['case_id'] for c in pending], banks=list(range(10))))
        render = runtime.renderer
        with patch.object(runtime, 'FreshPolicy', LockedResetPolicy), \
                patch.object(runtime, 'verified_arms', lambda case: replacement(case, plan)):
            for task in sorted({c['task_index'] for c in pending}):
                order = checked['shards'][task]['execution_order']
                group = [c for c in pending if c['task_index'] == task]
                with patch.object(runtime, 'renderer', lambda path, suite, mode:
                                  render(path.with_name(f'task{task}_{path.name}'), suite, mode)):
                    runtime.evaluate(checked, order, group, out)
        missing = [c['case_id'] for c in pending if len(replacement(c, plan)) < 3]
        panel.write(out / 'shard.json', dict(completed_cases=len(pending) - len(missing), missing_cases=missing))
        assert not missing, missing


def report(final):
    plan = checked_recovery()
    current = {}

    def preferred(case):
        old = original.verified_arms(case)
        cid = case['case_id']
        if len(old) == 3 or cid not in plan['cases']:
            return old
        replayed = replacement(case, plan)
        if len(replayed) == 3:
            current[cid] = {arm: row['job'] for arm, row in replayed.items()}
            return replayed
        return old

    with patch.object(fresh_panel_report, 'verified_arms', preferred):
        amendment.report(final)
    if final:
        panel.write(HERE / 'fresh_panel_results/reset_recovery_audit.json', dict(recovery=panel.sha(PLAN),
                    replacements=current, retained_anchor_receipts={key: plan['cases'][key]['archived_anchor']
                    for key in current}))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('lock', 'run', 'report', 'final'))
    args = parser.parse_args()
    if args.command == 'lock':
        lock()
    elif args.command == 'run':
        run()
    else:
        report(args.command == 'final')
