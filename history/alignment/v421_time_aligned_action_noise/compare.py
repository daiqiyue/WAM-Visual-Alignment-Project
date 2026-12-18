"""Pair completed changes to action sampling on the already exposed development roster."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import random

from v33.common import now, sha, write
from v415_visual_recovery_bound.probe import read


BASE = Path(__file__).resolve().parent
PROJECT = BASE.parent
LEGACY = PROJECT / 'v289_observation_refresh'
FRESH = PROJECT / 'v420_four_step_feedback'
BEST = PROJECT / 'v398_texture_rank_routing/verified_actual_prefix_140.json'
HARD = PROJECT / 'v415_visual_recovery_bound/comparison.json'
GROUPS = ('Clean', 'Plus', 'Light Conditions', 'Background Textures', 'Sensor Noise')


def paired(rows, treatment, control):
    partitions = defaultdict(list)
    for row in rows:
        partitions[row['task']].append(int(row[treatment]) - int(row[control]))
    assert len(partitions) == 10
    groups = list(partitions.values())
    rng = random.Random(421)
    draws = []
    for _ in range(3000):
        sample = rng.choices(groups, k=len(groups))
        draws.append(100 * sum(map(sum, sample)) / sum(map(len, sample)))
    draws.sort()
    return dict(treatment=treatment, control=control,
                wins=sum(row[treatment] and not row[control] for row in rows),
                losses=sum(row[control] and not row[treatment] for row in rows),
                difference_pp=100 * sum(map(sum, groups)) / len(rows),
                task_resampling_interval_pp=[draws[75], draws[2924]])


def compare(full):
    checkpoint, inputs, sources = None, {}, {}
    for label, base in [('fresh_midpoint', FRESH), *([('time_aligned', BASE)] if full else [])]:
        plan_path, result_path = base / 'plan.json', base / 'verified.json'
        plan, result = read(plan_path), read(result_path)
        assert plan['new_policy_updates'] == result['new_optimizer_updates'] == result['formal_cases'] == 0
        assert result['plan'] == plan['identity_sha256'] and result['directly_scored_rollouts'] == 140
        assert [x['case'] for x in result['rows']] == plan['cases']
        key = (plan['protocol'], plan['checkpoint']['receipt']['sha256'])
        checkpoint = checkpoint or key
        assert key == checkpoint
        inputs[label] = {row['case']: row for row in result['rows']}
        sources.update({str(path): sha(path) for path in (plan_path, result_path)})
    old_plan, old_result = LEGACY / 'closed_loop_plan.json', LEGACY / 'closed_loop/verified.json'
    old_lock, previous, best, hard = map(read, (old_plan, old_result, BEST, HARD))
    assert previous['plan'] == old_lock['identity_sha256'] and previous['new_score_count'] == 140
    assert (old_lock['protocol_sha256'], old_lock['checkpoint']['receipt']['sha256']) == checkpoint
    assert best['protocol'] == checkpoint[0] and best['actual_completed'] == 140
    prior = {row['case_id']: row for row in previous['rows']}
    strongest = {row['case']: row for row in best['rows']}
    hard_cases = {row['case'] for row in hard['rows']}
    assert len(hard_cases) == 24 and prior.keys() == strongest.keys() and len(prior) == 140
    assert all(records.keys() == prior.keys() for records in inputs.values())
    output = []
    for case, row in prior.items():
        routed = strongest[case]
        assert row['category'] == routed['category'] and bool(row['native']) == routed['native_success']
        trial = dict(case=case, task=row['task_index'], category=row['category'], suite=row['suite'],
                     native=bool(row['native']), same_midpoint=row['refresh'], best_development=routed['success'])
        for name, records in inputs.items():
            new = records[case]
            assert (new['category'], new['suite'], new['native']) == (row['category'], row['suite'], row['native'])
            trial[name] = new['success']
        output.append(trial)

    controls = ('native', 'same_midpoint', 'best_development')
    pairs = [('fresh_midpoint', control) for control in controls]
    if full:
        pairs.extend(('time_aligned', control) for control in (*controls, 'fresh_midpoint'))
    summary = {}
    for group in GROUPS:
        rows = [r for r in output if r['suite'] == 'plus'] if group == 'Plus' else [r for r in output if r['category'] == group]
        expected = {'Clean': 20, 'Plus': 120}.get(group, 40)
        assert len(rows) == expected
        summary[group] = dict(n=len(rows), counts={a: sum(row[a] for row in rows) for a in (*controls, *inputs)},
                              comparisons=[paired(rows, a, b) for a, b in pairs])
    sources.update({str(p): sha(p) for p in (old_plan, old_result, BEST, HARD, Path(__file__))})
    result = dict(utc=now(), protocol=checkpoint[0], checkpoint=checkpoint[1], shared_formal_held_out=True,
                  summaries=summary, hard_background_successes={a: [r['case'] for r in output if r['case'] in hard_cases and r[a]]
                                                                for a in (*controls, *inputs)}, rows=output, sources=sources)
    path = BASE / ('paired_final.json' if full else 'paired_independent_midpoint.json')
    assert not path.exists()
    write(path, result)
    print('DIRECT_ACTION_NOISE_COMPARISON', {g: data['counts'] for g, data in summary.items()}, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--include-aligned', action='store_true')
    compare(parser.parse_args().include_aligned)
