"""Evaluate the clean-calibrated contact-loss return on the fixed development cases."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ..camera_geometry_gate.qualify import read, sha, write
from ..first_grasp_gate import direct as first, shadow as panel
from ..first_grasp_gate.physical_readback import trial
from ..later_grasp_gate import direct as later, hold_loss, hold_loss_shadow
from ..layout_support_diagnostic.closure_timing import read_bank
from . import alarm_physics, carry_check


HERE = carry_check.HERE
LOCK = HERE/'hold_return_lock.json'
ADMISSION = HERE/'hold_return_admission.json'
PHYSICS = HERE/'alarm_physics_verified.json'
ARM = 'grasp_loss_return'


def freeze():
    development = panel.checked()
    parent, earlier = (read(p) for p in (carry_check.BASE, later.EARLIER))
    assert parent['lock'] == sha(later.LOCK) and earlier['lock'] == sha(first.LOCK)
    mapped = read(alarm_physics.HOLD)
    assert mapped['new_policy_scores'] == mapped['plus_training_inputs'] == 0
    names = read(Path(development['mapping']))['instruction_map']
    before = {r['case']: r for r in parent['rows']}
    first_before = {r['case']: r['receipt'] for r in earlier['rows']}
    cases = {r['case']: dict(task=r['clean_bank_task'], expected=r['proposal']) for r in mapped['proposals']}
    assert len(cases) == 11 and all(r['expected'] for r in cases.values())
    clean, = [cid for cid in cases if before[cid]['category'] == 'Clean']
    smoke_task = cases[clean]['task']
    fixture = min(r['case'] for r in mapped['rows'] if r['case'] not in cases and r['category'] == 'Clean'
                  and r['clean_bank_task'] == smoke_task)
    cases[fixture] = dict(task=smoke_task, expected=None)
    files = {Path(__file__), HERE/'hold_return_protocol.md', HERE/'HOLD_RETURN.sbatch', HERE/'HOLD_DISPATCH.sbatch',
             alarm_physics.HOLD, alarm_physics.LOCK, panel.PLAN, panel.RECEIPTS, Path(development['mapping']),
             carry_check.BASE, later.EARLIER, later.LOCK, first.LOCK, hold_loss_shadow.LOCK, hold_loss.DETECTOR,
             Path(first.__file__), Path(later.__file__), Path(hold_loss.__file__), later.CALIBRATION, later.shadow.LOCK}
    _, _, bank_sources = read_bank()
    files.update(bank_sources)
    for cid, item in cases.items():
        parent_row = before[cid]
        replaced = parent_row['new_direct_receipt'] or first_before[cid]
        if replaced:
            marker = Path(replaced)
            path = marker.with_name('verified.json')
            evidence = read(marker)
            assert sha(path) == (evidence.get('receipt') or evidence['source'])
            files.add(marker)
        else:
            source = development['records'][cid]
            path = Path(source['receipt'])
            assert sha(path) == source['digest']
        record, paths = trial(path)
        assert record['success'] == bool(parent_row['later_grasp'])
        assert names[record['first']['instruction']] == item['task']
        files.update(Path(p) for p in paths.values())
        item.update(reference=str(path), success=record['success'])
    for p, digest in read(panel.RECEIPTS)['receipts'].items():
        path = Path(p)
        record = read(path)
        cid = record['case']
        if cid in cases and record['condition'] == 'native':
            assert 'native' not in cases[cid] and sha(path) == digest
            assert record['first'] == read(Path(cases[cid]['reference']))['first']
            cases[cid]['native'] = str(path)
            files.add(path)
    assert all('native' in item for item in cases.values())
    rest = sorted(set(cases)-{fixture, clean})
    groups = [[fixture, clean], *(rest[i:i + 2] for i in range(0, len(rest), 2))]
    write(LOCK, dict(sources={str(f): sha(f) for f in sorted(files)}, cases=cases, groups=groups,
                     checkpoint=development['checkpoint'], min_supported=6, min_failed_supported=3,
                     plus_training_inputs=0, step_limit=520))
    print('Frozen aperture-drop control cases', [len(g) for g in groups], flush=True)


def checked():
    plan = read(LOCK)
    assert plan['step_limit'] == 520 and plan['plus_training_inputs'] == 0
    assert all(sha(Path(p)) == h for p, h in plan['sources'].items())
    return plan


def admit():
    plan = checked()
    proof = read(PHYSICS)
    assert proof['lock'] == sha(alarm_physics.LOCK)
    assert proof['plus_training_inputs'] == proof['new_policy_rollouts'] == 0
    assert all(sha(Path(p)) == h for p, h in proof['sources'].items())
    rows = [r for r in proof['rows'] if r['hold_alarm']]
    assert {r['case'] for r in rows} == {c for c, x in plan['cases'].items() if x['expected']}
    supported = [r for r in rows if r['hold_alarm']['lost_unsatisfied_roles']]
    fails = [r['case'] for r in supported if not r['guarded_outcome']]
    passed = len(supported) >= plan['min_supported'] and len(fails) >= plan['min_failed_supported']
    write(ADMISSION, dict(lock=sha(LOCK), physics=sha(PHYSICS), passed=passed,
                          supported=[r['case'] for r in supported], previously_failed_supported=fails,
                          new_policy_rollouts=0, plus_training_inputs=0))
    print('GRASP_LOSS_ADMISSION', 'pass' if passed else 'not_admitted', len(supported), len(fails), flush=True)


class HoldGuard:
    def __init__(self, policy, native, previous, bank, bounds, detector):
        self.policy, self.native, self.previous = policy, native, previous
        self.bank, self.bounds, self.detector = bank, bounds, detector
        self.reset()

    def reset(self):
        self.previous.reset()
        self.poses, self.proposal, self.rejected = [], None, False

    def __call__(self, current, seed):
        if self.proposal is not None:
            return self.native(self.policy, current, seed)
        self.poses.append(current.proprio.copy())
        task = self.policy.names.get(current.instruction)
        tick = 8*self.policy.calls
        if (tick >= 32 and task in self.bounds and self.policy.choice == 'retrieval'
                and self.previous.switch is None and self.previous.early.switch is None and not self.rejected):
            prefix = np.asarray(self.previous.early.commands)
            assert len(prefix) == tick
            alarms = hold_loss.alarms(prefix, self.poses, self.detector)
            if alarms and alarms[-1]['tick'] == tick and alarms[-1]['drop_m'] > self.bounds[task]:
                available = [e for e, seq in self.bank[task].items()
                             if np.array_equal(seq[:tick], prefix[:min(tick, len(seq))])]
                if available and all(len(self.bank[task][e]) > tick for e in available):
                    donor = self.policy.selected
                    assert donor['e'] in available and tick < len(donor['cmd'])
                    self.proposal = dict(alarms[-1], compatible_clean_donors=available, threshold_m=self.bounds[task])
                    return self.native(self.policy, current, seed)
                self.rejected = True
        return self.previous(current, seed)


def accepted(cid):
    files = list(HERE.glob(f'hold_return_GPU_*/{cid}/{ARM}/router/hold_return_verified.json'))
    if not files:
        return None
    path, = files
    receipt = path.with_name('verified.json')
    proof, metadata = read(path), read(receipt)
    assert proof['receipt'] == sha(receipt) and proof['case'] == cid
    assert proof['lock'] == metadata['execution'] == sha(LOCK)
    assert proof['success'] == metadata['success']
    assert all(sha(receipt.with_name(p)) == h for p, h in metadata['assets'].items())
    return dict(proof, path=str(path))


def run(slot):
    from ..heldout_reporting import confirm_execution as actor

    plan, development = checked(), panel.checked()
    decision = read(ADMISSION)
    assert decision['passed'] and decision['lock'] == sha(LOCK) and decision['physics'] == sha(PHYSICS)
    if slot:
        assert all(accepted(c) for c in plan['groups'][0])
    bank, _, _ = read_bank()
    calibration = read(later.CALIBRATION)
    late_floor = {t: calibration['floors'][str(t)] for t in read(later.shadow.LOCK)['qualified_clean_tasks']}
    attempts = defaultdict(dict)
    for record in calibration['attempts']:
        attempts[record['task']][record['episode']] = record
    bounds = {int(k): v for k, v in read(hold_loss_shadow.LOCK)['eligible'].items()}
    out = HERE/f"hold_return_GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    with actor.live(plan['checkpoint'], out) as (allocation, policy, registration):
        native = actor.renderer.old.Policy.action
        fallback = later.LaterGuard(policy, native, bank, late_floor, attempts)
        guard = HoldGuard(policy, native, fallback, bank, bounds, read(hold_loss.DETECTOR))
        with actor.renderer.renderer(out/'renderer', policy.ext.rt.mode) as (process, pipe):
            with patch.object(policy, 'action', guard):
                for cid in plan['groups'][slot]:
                    if accepted(cid):
                        continue
                    witness = plan['cases'][cid]
                    case = development['records'][cid]['case']
                    path = Path(witness['reference'])
                    parent = read(path)
                    native_packet = read(Path(witness['native']))['first_packet']
                    start = actor.pre_action(pipe, case, parent['first'])
                    guard.reset()
                    dest = actor.condition_directory(out/cid, ARM)
                    result = actor.run_arm(case, start, ARM, 'router', native_packet, policy, registration,
                                           process, pipe, dest, sha(LOCK), plan['checkpoint']['digest'])
                    assert guard.proposal == witness['expected'], (cid, guard.proposal, witness['expected'])
                    old, new = path.with_name('actions.npy'), dest/'actions.npy'
                    assert sha(old) == parent['assets'][old.name] and sha(new) == result['assets'][new.name]
                    if guard.proposal:
                        tick = guard.proposal['tick']
                        assert result['choice'] == 'retrieval'
                        assert fallback.switch is None and fallback.early.switch is None
                        before, after = (np.load(p, allow_pickle=False) for p in (old, new))
                        assert min(len(before), len(after)) > tick
                        np.testing.assert_array_equal(before[:tick], after[:tick])
                    else:
                        tick = None
                        assert sha(old) == sha(new) and result['success'] == parent['success']
                    write(dest/'hold_return_verified.json', dict(lock=sha(LOCK), receipt=sha(dest/'verified.json'),
                          case=cid, proposal=guard.proposal, parent=parent['success'], success=result['success'],
                          steps=result['steps'], reason=result['reason'], identity_prefix=tick))
                    print('Verified grasp loss return', cid, tick, parent['success'], result['success'], flush=True)
    write(out/'completed.json', dict(lock=sha(LOCK), job=allocation['JobId'], slot=slot, cases=plan['groups'][slot]))


def report():
    plan, original = checked(), read(carry_check.BASE)
    receipts = {cid: accepted(cid) for cid in plan['cases']}
    assert all(receipts.values()) and len(receipts) == 12
    counts, rows = Counter(), []
    for r in original['rows']:
        cid, category, before = r['case'], r['category'], bool(r['later_grasp'])
        direct = receipts.get(cid)
        if direct:
            assert direct['parent'] == before and direct['proposal'] == plan['cases'][cid]['expected']
        after = before if direct is None else direct['success']
        for group in (category,) if category == 'Clean' else (category, 'OOD seven'):
            for metric, value in (('n', 1), ('parent', before), ('after', after),
                                  ('wins', after > before), ('losses', after < before)):
                counts[group, metric] += value
        rows.append(dict(case=cid, category=category, parent=before, after=after, direct=direct))
    metrics = {g: {k: v for (grp, k), v in counts.items() if grp == g} for g, _ in counts}
    assert metrics['Clean']['n'] == 40 and metrics['OOD seven']['n'] == 280
    write(HERE/'hold_return_verified.json', dict(lock=sha(LOCK), admission=sha(ADMISSION), parent=sha(carry_check.BASE),
          rows=rows, metrics=metrics, new_rollouts=12, reused=308, plus_training_inputs=0))
    print('Grasp loss return outcomes', metrics, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('mode', choices=('freeze', 'admit', 'run', 'report'))
    cli.add_argument('slot', type=int, nargs='?')
    args = cli.parse_args()
    if args.mode == 'run':
        run(args.slot)
    else:
        {'freeze': freeze, 'admit': admit, 'report': report}[args.mode]()
