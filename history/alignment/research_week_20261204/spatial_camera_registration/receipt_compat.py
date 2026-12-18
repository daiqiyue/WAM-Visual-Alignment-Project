"""Adapt variant folders to the unchanged archived actor receipt contract."""

from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from research_week_20261204.camera_geometry_gate.qualify import read, sha, write

from . import control


HERE = Path(__file__).resolve().parent
LOCK = HERE / 'receipt_compat_lock.json'
VALIDATOR = HERE.parent / 'clean_appearance_router/expanded_panel.py'


def freeze():
    saved = read(control.LOCK)
    assert all(sha(Path(path)) == digest for path, digest in saved['sources'].items())
    paths = [Path(__file__), VALIDATOR, HERE / 'CONTROL_COMPAT.sbatch', HERE / 'REPORT_COMPAT.sbatch', control.LOCK]
    write(LOCK, dict(control=sha(control.LOCK), sources={str(path): sha(path) for path in paths},
                     added_policy_changes=0, modifications_to_saved_receipts=0,
                     description='Validate existing variant files through a temporary retrieval alias. Reuse every valid rollout.'))


def execute(mode, stage, slots):
    from research_week_20261204.camera_geometry_gate import camera_closedloop as camera

    lock = read(LOCK)
    assert lock['control'] == sha(control.LOCK)
    assert all(sha(Path(path)) == digest for path, digest in lock['sources'].items())
    canonical_check = camera.runner.checked_arm

    def checked(path, case, identity):
        if identity != lock['control'] or path.parent.name not in control.CANDIDATES:
            return canonical_check(path, case, identity)
        known = read(path)
        assert known['variant'] == path.parent.name and known['arm'] == 'retrieval' and known['choice'] == 'retrieval'
        with TemporaryDirectory(prefix='spatial-reg-receipt-') as temporary:
            alias = Path(temporary) / 'retrieval'
            alias.mkdir()
            for name in (path.name, *camera.runner.ARTIFACTS):
                (alias / name).symlink_to(path.with_name(name).resolve(strict=True))
            result = canonical_check(alias / path.name, case, identity)
        result['receipt'] = str(path)
        return result

    with patch.object(camera.runner, 'checked_arm', checked):
        if mode == 'run':
            control.run(stage, slots)
        else:
            control.report(stage)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('freeze', 'run', 'report'))
    parser.add_argument('stage', nargs='?')
    parser.add_argument('slots', nargs='*', type=int)
    a = parser.parse_args()
    if a.mode == 'freeze':
        freeze()
    else:
        execute(a.mode, a.stage, a.slots)
