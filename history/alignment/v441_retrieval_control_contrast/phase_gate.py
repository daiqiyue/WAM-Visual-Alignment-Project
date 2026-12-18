"""Test a fixed two-condition trigger for the original matched-pose correction."""

from argparse import ArgumentParser
from pathlib import Path

from analyze import RETRIEVAL, ROOT, hash_file, read, write_new


REPORT = ROOT / 'completed.json'
PLAN = ROOT / 'phase_gate_plan.json'


def freeze():
    write_new(PLAN, dict(sources={str(p): hash_file(p) for p in (REPORT, RETRIEVAL, Path(__file__))},
        condition='DINOv3 similarity is below the previously locked clean cutoff AND a sustained close is pending in the native plan',
        substitution='Use original matched patch pose conditional on both signals. Keep native gripper and use complete native chunk otherwise.',
        fixed_control='Use position-shifted patch pose at the same trigger positions. Rotation, translation, coverage and task split are reported for every group.',
        action_reference='The same published 40+40 dev states and 20 clean held examples as v440. This is a post-v441 development hypothesis with a locked computation, not independent replication.',
        fit=False, updates=0, new_rollouts=0))


def report(rows, shifted):
    for name in ('xyz', 'rotation'):
        changes = []
        for row in rows:
            original = row['rms']['native'][name]
            is_active = row['native_pending_close'] and row['low_clean_support']
            if is_active and shifted:
                value = row['shifted_pose_rms'][name]
            else:
                value = row['rms']['matched_pose'][name] if is_active else original
            changes.append((original, value))
        yield name, dict(before=sum(a for a, _ in changes) / len(changes),
                         gated=sum(b for _, b in changes) / len(changes),
                         better=sum(b < a - 1e-12 for a, b in changes),
                         worse=sum(b > a + 1e-12 for a, b in changes))


def run():
    lock = read(PLAN)
    assert all(hash_file(Path(file)) == hash_ for file, hash_ in lock['sources'].items())
    contrast, reference = read(REPORT), read(RETRIEVAL)
    # The v440 audit already scored the shifted pose at the identical archived target.
    scores = {r['episode']: r['metrics']['shifted_patch'] for r in reference['clean']}
    scores.update({k: r['metrics']['shifted_patch'] for k, r in reference['plus'].items()})
    results = {}
    for name, cases in contrast['rows'].items():
        for r in cases:
            r['shifted_pose_rms'] = scores[r['case'] if 'case' in r else r['episode']]
        selected = [r for r in cases if r['native_pending_close'] and r['low_clean_support']]
        results[name] = dict(total=len(cases), triggered=[r.get('case', r.get('episode')) for r in selected],
                             matched_all=dict(report(cases, False)), shifted_all=dict(report(cases, True)),
                             matched_trigger_only=dict(report(selected, False)) if selected else None,
                             shifted_trigger_only=dict(report(selected, True)) if selected else None)
    write_new(ROOT / 'phase_gate_completed.json', dict(plan_sha256=hash_file(PLAN), results=results,
              applied_counterfactually=True, updates=0, new_rollouts=0))
    for group, row in results.items():
        print(group, len(row['triggered']), row['matched_all'], row['shifted_all'])


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=('freeze', 'run'))
    {'freeze': freeze, 'run': run}[cli.parse_args().action]()
