"""Test all five persistent empty-carry alarms in full closed-loop episodes."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ..camera_geometry_gate.qualify import read, sha, write
from ..first_grasp_gate import direct as first, shadow as panel
from ..later_grasp_gate import direct as later
from ..layout_support_diagnostic.closure_timing import read_bank
from . import carry_check as carry


HERE = carry.HERE
LOCK = HERE / 'carry_return_lock.json'
SHADOW = HERE / 'carry_shadow_verified.json'
PROTOCOL = HERE / 'carry_return_protocol.md'
ARM = 'persistent_empty_return'


def freeze():
    evidence = read(SHADOW)
    development = panel.checked()
    combined = read(carry.BASE)
    earlier = read(later.EARLIER)
    assert evidence['lock'] == sha(carry.LOCK)
    assert evidence['new_policy_scores'] == evidence['plus_training_inputs'] == 0
    assert all(sha(Path(p)) == h for p, h in evidence['sources'].items())
    assert combined['lock'] == sha(later.LOCK) and earlier['lock'] == sha(first.LOCK)
    assert len(development['records']) == len(combined['rows']) == 320
    parents = {r['case']: r for r in combined['rows']}
    first_parents = {r['case']: r for r in earlier['rows']}
    _, _, bank_sources = read_bank()
    inputs = {
        Path(__file__), PROTOCOL, SHADOW, carry.LOCK, carry.BASE, later.LOCK,
        later.EARLIER, first.LOCK, panel.PLAN, panel.RECEIPTS, Path(carry.__file__),
        Path(first.__file__), Path(later.__file__), later.CALIBRATION, later.shadow.LOCK,
        HERE / 'CARRY_RETURN_GPU.sbatch', HERE / 'CARRY_RETURN_REPORT.sbatch',
    }
    cases = {}
    candidates = {r['case']: r for r in evidence['proposals']}
    for cid, row in sorted(candidates.items()):
        comparison = parents[cid]
        replacement = comparison['new_direct_receipt'] or first_parents[cid]['receipt']
        if replacement:
            marker = Path(replacement)
            reference = marker.with_name('verified.json')
            marker_record = read(marker)
            assert sha(reference) == (marker_record.get('receipt') or marker_record['source'])
            inputs.add(marker)
        else:
            reference = Path(development['records'][cid]['receipt'])
            assert sha(reference) == development['records'][cid]['digest']
        detail = read(reference)
        assert detail['case'] == cid
        assert detail['success'] == row['prior_success'] == bool(comparison['later_grasp'])
        inputs.add(reference)
        cases[cid] = dict(proposal=row['new_return'], parent=str(reference), parent_success=detail['success'])
    for p, digest in read(panel.RECEIPTS)['receipts'].items():
        path = Path(p)
        record = read(path)
        cid = record['case']
        if cid in cases and record['condition'] == 'native':
            assert 'native' not in cases[cid] and sha(path) == digest
            assert record['first'] == read(Path(cases[cid]['parent']))['first']
            cases[cid]['native'] = str(path)
            inputs.add(path)
    assert len(cases) == 5 and all('native' in r for r in cases.values())
    assert sum(r['parent_success'] for r in cases.values()) == 2
    order = sorted(cases)
    groups = [[order[0]], order[1:3], order[3:]]
    inputs.update(bank_sources)
    write(LOCK, dict(sources={str(p): sha(p) for p in sorted(inputs)},
                     cases=cases, groups=groups, checkpoint=development['checkpoint'],
                     plus_training_inputs=0, step_limit=520))
    print('Frozen carry returns', [len(x) for x in groups], flush=True)


def checked():
    plan = read(LOCK)
    assert plan['step_limit'] == 520 and plan['plus_training_inputs'] == 0
    assert all(sha(Path(p)) == h for p, h in plan['sources'].items())
    return plan


class CarryGuard:
    def __init__(self, policy, native, fallback, bank, schedules, floors):
        self.policy, self.native, self.fallback = policy, native, fallback
        self.bank, self.schedules, self.floors = bank, schedules, floors
        self.times = {t: {tick for notes in slots.values() for tick, role in notes.items() if role in floors[t]}
                      for t, slots in schedules.items()}
        self.reset()

    def reset(self):
        self.fallback.reset()
        self.poses, self.proposal = [], None

    def __call__(self, current, seed):
        if self.proposal is not None:
            return self.native(self.policy, current, seed)
        self.poses.append(current.proprio.copy())
        task = self.policy.names.get(current.instruction)
        tick = carry.PACKET * self.policy.calls
        if (tick in self.times.get(task, ()) and self.policy.choice == 'retrieval'
                and self.fallback.switch is None and self.fallback.early.switch is None):
            observed = np.asarray(self.fallback.early.commands)
            assert len(observed) == tick
            for at, role, donors in carry.eligible_ticks(
                    observed, self.bank[task], self.schedules[task], self.floors[task], tick):
                if at != tick:
                    continue
                donor = self.policy.selected
                assert donor['e'] in donors and tick < len(donor['cmd'])
                aperture = float(max(carry.widths(self.poses[-2:])))
                floor = self.floors[task][role]
                if aperture < floor:
                    self.proposal = dict(tick=tick, role=role, aperture_m=aperture, floor_m=floor, donors=donors)
                    return self.native(self.policy, current, seed)
        return self.fallback(current, seed)


def accepted(cid):
    paths = list(HERE.glob(f'carry_return_GPU_*/{cid}/{ARM}/router/carry_verified.json'))
    if not paths:
        return None
    path, = paths
    proof = read(path)
    receipt = path.with_name('verified.json')
    result = read(receipt)
    assert proof['case'] == cid and proof['lock'] == result['execution'] == sha(LOCK)
    assert proof['receipt'] == sha(receipt)
    assert proof['success'] == result['success'] == (result['reason'] == 'simulator_success')
    assert result['reason'] in ('520_step_limit', 'simulator_success')
    assert all(sha(receipt.with_name(n)) == h for n, h in result['assets'].items())
    return dict(proof, path=str(path))


def run(slot):
    from ..heldout_reporting import confirm_execution as actor

    plan, development = checked(), panel.checked()
    if slot:
        assert all(accepted(cid) for cid in plan['groups'][0])
    bank, events, _ = read_bank()
    calibration = read(later.CALIBRATION)
    late_floors = {t: calibration['floors'][str(t)] for t in read(later.shadow.LOCK)['qualified_clean_tasks']}
    attempts = defaultdict(dict)
    for row in calibration['attempts']:
        attempts[row['task']][row['episode']] = row
    floors = defaultdict(dict)
    for row in read(carry.LOCK)['roles'].values():
        floors[row['task']][row['role']] = row['floor_m']
    schedules = {t: {e: carry.schedule(cmd, events[t][e]['labels']) for e, cmd in bank[t].items()}
                 for t in floors}
    out = HERE / f"carry_return_GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    with actor.live(plan['checkpoint'], out) as (allocation, policy, registration):
        native = actor.renderer.old.Policy.action
        fallback = later.LaterGuard(policy, native, bank, late_floors, attempts)
        guard = CarryGuard(policy, native, fallback, bank, schedules, floors)
        with actor.renderer.renderer(out / 'renderer', policy.ext.rt.mode) as (process, pipe):
            with patch.object(policy, 'action', guard):
                for cid in plan['groups'][slot]:
                    if accepted(cid):
                        continue
                    witness = plan['cases'][cid]
                    case = development['records'][cid]['case']
                    parent_path = Path(witness['parent'])
                    parent, original_native = (read(p) for p in (parent_path, Path(witness['native'])))
                    start = actor.pre_action(pipe, case, parent['first'])
                    guard.reset()
                    dest = actor.condition_directory(out / cid, ARM)
                    result = actor.run_arm(case, start, ARM, 'router', original_native['first_packet'], policy,
                                           registration, process, pipe, dest, sha(LOCK), plan['checkpoint']['digest'])
                    assert result['choice'] == 'retrieval' and guard.proposal == witness['proposal'], guard.proposal
                    assert fallback.switch is None and fallback.early.switch is None
                    old, new = parent_path.with_name('actions.npy'), dest / 'actions.npy'
                    assert sha(old) == parent['assets'][old.name] and sha(new) == result['assets'][new.name]
                    before, after = (np.load(p, allow_pickle=False) for p in (old, new))
                    tick = guard.proposal['tick']
                    assert min(len(before), len(after)) > tick
                    np.testing.assert_array_equal(before[:tick], after[:tick])
                    write(dest / 'carry_verified.json', dict(lock=sha(LOCK), receipt=sha(dest / 'verified.json'),
                          case=cid, proposal=guard.proposal, parent=witness['parent_success'], success=result['success'],
                          reason=result['reason'], steps=result['steps'], identical_action_prefix=tick))
                    print('Verified persistent empty return', cid, tick, witness['parent_success'], result['success'],
                          flush=True)
    write(out / 'completed.json', dict(lock=sha(LOCK), slot=slot, job=allocation['JobId'], cases=plan['groups'][slot]))


def report():
    plan, parent = checked(), read(carry.BASE)
    evidence = {cid: accepted(cid) for cid in plan['cases']}
    assert len(evidence) == 5 and all(evidence.values())
    counts, rows = Counter(), []
    for row in parent['rows']:
        cid, category, baseline = row['case'], row['category'], bool(row['later_grasp'])
        proof = evidence.get(cid)
        if proof:
            assert proof['parent'] == baseline and proof['proposal'] == plan['cases'][cid]['proposal']
        score = proof['success'] if proof else baseline
        groups = (category,) if category == 'Clean' else (category, 'OOD seven')
        for group in groups:
            for key, value in (('n', 1), ('parent', baseline), ('candidate', score),
                               ('wins', score > baseline), ('losses', score < baseline)):
                counts[group, key] += value
        rows.append(dict(case=cid, category=category, parent=baseline, candidate=score, direct_receipt=proof))
    fields = ('n', 'parent', 'candidate', 'wins', 'losses')
    metrics = {g: {k: counts[g, k] for k in fields} for g in sorted({g for g, _ in counts})}
    assert metrics['Clean']['n'] == 40 and metrics['OOD seven']['n'] == 280
    write(HERE / 'carry_return_verified.json', dict(lock=sha(LOCK), parent=sha(carry.BASE), rows=rows,
          metrics=metrics, new_rollouts=5, reused_rollouts=315, plus_training_inputs=0))
    print('Persistent empty return outcomes', metrics, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('freeze', 'run', 'report'))
    parser.add_argument('slot', type=int, nargs='?')
    args = parser.parse_args()
    if args.mode == 'run':
        run(args.slot)
    else:
        {'freeze': freeze, 'report': report}[args.mode]()
