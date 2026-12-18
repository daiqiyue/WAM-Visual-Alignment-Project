"""Separate the rotation and gripper contributions when translation is restored."""

from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import numpy as np

from v33.common import digest, sha, write
from v419_background_command_components import probe as prior


ROOT = Path(__file__).resolve().parent
PLAN = ROOT / 'plan.json'
CONDITIONS = (
    ('clean_xyz_gripper', prior.BRANCH, [0, 1, 2, 6]),
    ('clean_xyz_rotation', prior.BRANCH, slice(0, 6)),
)
ARCHIVED = prior.BASE / 'verified.json'
READBACK = ROOT.parent / 'v433_motion_readout_development/recovery_command_readback.json'


def fixture():
    original = np.arange(56, dtype=np.float64).reshape(8, 7)
    clean = original + 0.25
    xyz_gripper = prior.mix(original, clean, CONDITIONS[0][2])
    xyz_rotation = prior.mix(original, clean, CONDITIONS[1][2])
    np.testing.assert_array_equal(xyz_gripper[:, :3], clean[:, :3])
    np.testing.assert_array_equal(xyz_gripper[:, 3:6], original[:, 3:6])
    np.testing.assert_array_equal(xyz_gripper[:, 6], clean[:, 6])
    np.testing.assert_array_equal(xyz_rotation[:, :6], clean[:, :6])
    np.testing.assert_array_equal(xyz_rotation[:, 6], original[:, 6])


def freeze():
    study = prior.read(ARCHIVED)
    report = prior.read(READBACK)
    assert study['privileged'] and study['actual_continuations'] == 48
    assert report['source_sha256'] == sha(ARCHIVED)
    prior.freeze()
    plan = prior.read(PLAN)
    assert set(plan['cases']) == set(study['pairs'])
    plan['sources'].update({str(path): sha(path) for path in (Path(__file__), ARCHIVED, READBACK)})
    plan['identity_sha256'] = digest({key: value for key, value in plan.items() if key != 'identity_sha256'})
    write(PLAN, plan)
    assert prior.checked() == plan
    print('XYZ_GRIPPER_ROTATION_LOCKED', plan['identity_sha256'], flush=True)


def audit(jobs):
    prior.audit(jobs)
    result = prior.read(ROOT / 'verified.json')
    frozen = prior.read(ARCHIVED)
    cases = {}
    for case, row in result['pairs'].items():
        cases[case] = {**frozen['pairs'][case], **row}
    assert len(cases) == 24
    candidates = [name for name, _, _ in CONDITIONS]
    a, b = candidates
    summary = dict(
        cases=len(cases),
        conditions={name: sum(row[name] for row in cases.values())
                    for name in (*candidates, 'native', 'full_visual', 'clean_translation', 'clean_rotation_gripper')},
        xyz_gripper_only=[case for case, row in cases.items() if row[a] and not row[b]],
        xyz_rotation_only=[case for case, row in cases.items() if row[b] and not row[a]],
        both_new_conditions=[case for case, row in cases.items() if row[b] and row[a]],
        privileged=True, direct_scores=0, new_updates=0,
        pairs=cases, source_hashes={str(path): sha(path) for path in (ARCHIVED, ROOT / 'verified.json')},
    )
    write(ROOT / 'paired_summary.json', summary)
    print('XYZ_GRIPPER_ROTATION_VERIFIED', summary['conditions'], flush=True)


def main():
    cli = ArgumentParser(description=__doc__)
    stages = cli.add_subparsers(dest='stage', required=True)
    stages.add_parser('fixture')
    stages.add_parser('freeze')
    stages.add_parser('run').add_argument('shard', type=int, choices=range(prior.replay.SHARDS))
    stages.add_parser('audit').add_argument('jobs', nargs='+')
    args = vars(cli.parse_args())
    with patch.multiple(prior, BASE=ROOT, PLAN=PLAN, CONDITIONS=CONDITIONS, fixture=fixture):
        {'fixture': fixture, 'freeze': freeze, 'run': prior.run, 'audit': audit}[args.pop('stage')](**args)


if __name__ == '__main__':
    main()
