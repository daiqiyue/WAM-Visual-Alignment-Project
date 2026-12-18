"""Read physical milestones from the already scored gripper-phase actions."""

from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

from v33.common import sha, write
from v408_gated_atlas_failure_stages import replay as engine
from v410_gripper_phase_atlas import development as phase


BASE = Path(__file__).resolve().parent
PLAN = BASE / 'plan.json'


def audit(jobs):
    engine.audit(jobs)
    current = engine.read(BASE / 'verified.json')
    full = engine.read(phase.PHY)
    controls = {row['case']: row for row in full['rows']}
    assert len(controls) == len(current['rows']) == 40
    comparisons = []
    for row in current['rows']:
        other = controls[row['case']]
        assert row['baseline'] == other['baseline'] and row['target'] == other['target']
        native, ungated, gated = row['baseline'], other['atlas'], row['atlas']
        comparisons.append(dict(case=row['case'], task=row['task'], target=row['target'],
                                native=native, full_rgb=ungated, phase=gated))
    write(BASE / 'paired_physical.json', dict(rows=comparisons, original_scored_rollouts_only=True,
          source_sha256={str(p): sha(p) for p in (BASE / 'verified.json', phase.PHY)}))
    print('PHASE_BACKGROUND_OUTCOME_CHANGES', [
        (row['case'], row['native']['first_move_2cm'], row['full_rgb']['first_move_2cm'], row['phase']['first_move_2cm'])
        for row in comparisons if row['native']['success'] != row['phase']['success']], flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('freeze', 'replay', 'audit'))
    parser.add_argument('items', nargs='+')
    args = parser.parse_args()
    with patch.multiple(engine, BASE=BASE, PLAN=PLAN, atlas=phase):
        if args.stage == 'freeze':
            engine.freeze(*args.items)
        elif args.stage == 'replay':
            engine.replay(int(args.items[0]))
        else:
            audit(args.items)
