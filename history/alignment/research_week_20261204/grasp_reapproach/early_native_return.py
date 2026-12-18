"""Test early native takeover on the exact matched empty-grasp development cohort."""

from argparse import ArgumentParser
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from ..camera_geometry_gate.qualify import read, sha, write
from . import carry_return, verified_empty_return as late


HERE = carry_return.HERE
OUT = HERE / 'early_native_return'
LOCK = OUT / 'lock.json'
ARM = 'early_native_return'
PACKET = 8
LEAD_PACKETS = 2


def takeover_tick(close_begin):
    return ((close_begin - 1) // PACKET - LEAD_PACKETS) * PACKET


def freeze():
    with late.scoped():
        previous = carry_return.checked()
    late_result = read(late.REPORT)
    assert late_result['lock'] == sha(late.LOCK) and late_result['diagnostic_cases'] == 16
    assert late_result['metrics'] == {'before': 3, 'after': 3, 'wins': 0, 'losses': 0}
    assert late_result['plus_training_inputs'] == 0 and not late_result['deployed_policy_result']
    physics = read(late.PHYSICS)
    assert physics['plus_training_inputs'] == physics['new_policy_rollouts'] == 0
    observed = {row['case']: row['first_carry_alarm'] for row in physics['rows']}
    paired = {row['case']: row for row in late_result['paired']}
    assert set(paired) == set(previous['cases'])
    files = [Path(__file__), HERE / 'early_native_return.md', HERE / 'EARLY_NATIVE_RETURN_GPU.sbatch',
             HERE / 'EARLY_NATIVE_RETURN_CPU.sbatch', late.LOCK, late.REPORT, late.PHYSICS]
    starts = {}
    for cid, old in previous['cases'].items():
        alarm = observed[cid]
        event = alarm['contact']
        assert event['still_empty_before_goal'] and event['later_grasp_same_closure'] is None
        assert (alarm['tick'], event['role']) == (old['proposal']['tick'], old['proposal']['role'])
        assert paired[cid]['before'] == old['parent_success']
        end, switch = event['close_begin'], takeover_tick(event['close_begin'])
        assert 0 < switch < end <= alarm['tick']
        parent, native = Path(old['parent']), Path(old['native'])
        files.extend([parent, native, parent.with_name('actions.npy'), Path(paired[cid]['receipt'])])
        starts[cid] = dict(old, proposal=dict(tick=switch, close_begin=end, late_tick=alarm['tick'],
                                             role=event['role']), late_success=paired[cid]['after'])
    order = [cid for group in previous['groups'] for cid in group]
    assert len(order) == len(set(order)) == len(starts) == 16
    groups = [order[:1], *[order[1 + i::4] for i in range(4)]]
    OUT.mkdir()
    write(LOCK, dict(previous, sources={**previous['sources'], **{str(p): sha(p) for p in files}},
                     cases=starts, groups=groups, selection='same 16 evaluated verified empty alarms',
                     ground_truth_chooses_intervention_only=True, lead_packets=LEAD_PACKETS))
    print('Early native return fixed groups', [len(g) for g in groups], sha(LOCK), flush=True)


class ScheduledReturn(carry_return.CarryGuard):
    def __call__(self, current, seed):
        if self.proposal is not None:
            return self.native(self.policy, current, seed)
        case_id = self.policy.case['case_id']
        wanted = self.targets[case_id]['proposal']
        tick = PACKET * self.policy.calls
        if tick == wanted['tick']:
            assert self.policy.choice == 'retrieval'
            assert self.fallback.switch is None and self.fallback.early.switch is None
            self.proposal = wanted
            return self.native(self.policy, current, seed)
        assert tick < wanted['tick']
        return self.fallback(current, seed)


def scoped():
    context = ExitStack()
    context.enter_context(patch.object(carry_return, 'HERE', OUT))
    context.enter_context(patch.object(carry_return, 'LOCK', LOCK))
    context.enter_context(patch.object(carry_return, 'ARM', ARM))
    context.enter_context(patch.object(carry_return, 'CarryGuard', ScheduledReturn))
    return context


def run(slot):
    ScheduledReturn.targets = read(LOCK)['cases']
    with scoped():
        carry_return.run(slot)


def report():
    with scoped():
        plan = carry_return.checked()
        evidence = {cid: carry_return.accepted(cid) for cid in plan['cases']}
    assert len(evidence) == 16 and all(evidence.values())
    rows = []
    for cid, start in plan['cases'].items():
        proof = evidence[cid]
        assert proof['proposal'] == start['proposal'] and proof['parent'] == start['parent_success']
        assert proof['identical_action_prefix'] == start['proposal']['tick']
        rows.append(dict(case=cid, category=start['category'], original=bool(start['parent_success']),
                         late=bool(start['late_success']), early=proof['success'], steps=proof['steps'],
                         timing=proof['proposal'], source=proof['path']))
    wins = sum(not row['original'] and row['early'] for row in rows)
    losses = sum(row['original'] and not row['early'] for row in rows)
    scores = {arm: sum(row[arm] for row in rows) for arm in ('original', 'late', 'early')}
    gate = wins - losses >= plan['min_net_gain'] and losses <= plan['max_lost_successes']
    write(OUT / 'verified.json', dict(lock=sha(LOCK), rows=rows, successes=scores, gains=wins,
                                     losses=losses, qualifies_action_opportunity=gate,
                                     diagnostic_only=True, plus_training_inputs=0))
    print('Paired early takeover', scores, 'gains', wins, 'losses', losses, 'gate', gate, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('freeze', 'run', 'report'))
    parser.add_argument('slot', type=int, nargs='?')
    args = parser.parse_args()
    if args.mode == 'run':
        run(args.slot)
    else:
        {'freeze': freeze, 'report': report}[args.mode]()
