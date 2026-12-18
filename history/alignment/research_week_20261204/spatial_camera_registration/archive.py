"""Store a verified reference bank and closed-loop evidence under the shared quota."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile
import json

from research_week_20261204.camera_geometry_gate.qualify import read, sha
from research_week_20261204.grasp_handoff.archive import publish

from . import control, receipt_compat, screen


HERE = Path(__file__).resolve().parent


def bundle(target, files):
    evidence = {str(path.relative_to(HERE)): h for path, h in files.items()}
    if not target.exists():
        with TemporaryDirectory(dir=HERE) as tmp:
            partial = Path(tmp) / target.name
            with ZipFile(partial, 'x', compression=ZIP_DEFLATED, compresslevel=6) as archive:
                for name, h in evidence.items():
                    raw = (HERE / name).read_bytes()
                    assert sha256(raw).hexdigest() == h
                    archive.writestr(name, raw)
                archive.writestr('SHA256.json', json.dumps(evidence, indent=2) + '\n')
            partial.replace(target)
    with ZipFile(target) as archive:
        assert set(archive.namelist()) == set(evidence) | {'SHA256.json'}
        assert json.loads(archive.read('SHA256.json')) == evidence
        assert all(sha256(archive.read(name)).hexdigest() == h for name, h in evidence.items())
    return sha(target)


def archive_screen(receipt):
    result = read(receipt)
    assert result['lock'] == sha(screen.LOCK) and result['plus_inputs'] == result['new_policy_rollouts'] == 0
    assets = {Path(path): h for path, h in result['assets'].items()}
    bank, = [path for path in assets if path.suffix == '.npz']
    paths = {p: sha(p) for p in (receipt, screen.LOCK, HERE / 'protocol.md')}
    paths.update({p: h for p, h in assets.items() if p != bank})
    target = HERE / 'clean_screen_evidence.zip'
    publish(HERE, {str(target): bundle(target, paths), str(bank): assets[bank]},
            'spatial_camera_registration', 'shared_screen.json', reserved_bytes=512_000_000)


def archive_controls(stage):
    assert stage in ('clean', 'viewpoint')
    assert read(receipt_compat.LOCK)['control'] == sha(control.LOCK)
    paths = {p: sha(p) for p in (control.LOCK, receipt_compat.LOCK, HERE / 'protocol.md')}
    count = 0
    for scope in (('clean',) if stage == 'clean' else ('clean', 'viewpoint')):
        summary = HERE / f'{scope}.json'
        result = read(summary)
        assert result['lock'] == sha(control.LOCK) and result['plus_training_inputs'] == 0
        paths[summary] = sha(summary)
        before = count
        for row in result['rows']:
            assert set(row['candidate']) == set(result['variants'])
            for variant, metadata in row['candidate'].items():
                receipt = Path(metadata['receipt'])
                proof = read(receipt)
                assert proof['case'] == row['case'] and proof['variant'] == variant and proof['execution'] == sha(control.LOCK)
                reset = receipt.parents[1] / 'qualified_start.json'
                assert read(reset)['first'] == read(reset)['second'] == proof['first']
                paths.update({receipt: sha(receipt), reset: sha(reset)})
                paths.update({receipt.with_name(name): h for name, h in proof['assets'].items()})
                count += 1
        assert count - before == result['new_rollouts']
    diagnostic = HERE / 'diagnostics.json'
    if stage == 'viewpoint' and diagnostic.exists():
        assert read(diagnostic)['control'] == sha(control.LOCK)
        paths[diagnostic] = sha(diagnostic)
    target = HERE / f'{stage}_control_evidence.zip'
    publish(HERE, {str(target): bundle(target, paths)}, 'spatial_camera_registration',
            f'shared_{stage}.json', reserved_bytes=512_000_000)


def archive_broad():
    from . import broad

    report = HERE / 'broad_result.json'
    outcome = read(report)
    assert outcome['lock'] == sha(broad.LOCK) and outcome['new_rollouts'] == 140 and outcome['plus_training_inputs'] == 0
    paths = {p: sha(p) for p in (report, broad.LOCK, HERE / 'broad_protocol.md')}
    for row in outcome['rows']:
        receipt = Path(row['receipt'])
        proof = read(receipt)
        assert proof['variant'] == 'scene_registration_router' and proof['case'] == row['case'] and proof['execution'] == outcome['lock']
        reset = receipt.parents[1] / 'qualified_start.json'
        assert read(reset)['first'] == read(reset)['second'] == proof['first']
        paths.update({receipt: sha(receipt), reset: sha(reset)})
        paths.update({receipt.with_name(name): h for name, h in proof['assets'].items()})
    target = HERE / 'broad_control_evidence.zip'
    publish(HERE, {str(target): bundle(target, paths)}, 'spatial_camera_registration',
            'shared_broad.json', reserved_bytes=512_000_000)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('screen', 'clean', 'viewpoint', 'broad'))
    parser.add_argument('result', type=Path, nargs='?')
    args = parser.parse_args()
    if args.stage == 'screen':
        archive_screen(args.result.resolve())
    elif args.stage == 'broad':
        archive_broad()
    else:
        archive_controls(args.stage)
