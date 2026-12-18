"""Preserve only completed new action and reset evidence on the team filesystem."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from research_week_20261204.grasp_handoff.archive import publish
from ..qualify import read, sha


HERE = Path(__file__).resolve().parent


def main(stage):
    lock = HERE / 'control_lock.json'
    report = HERE / {'clean': 'clean_control.json', 'fresh': 'independent_control.json'}[stage]
    result = read(report)
    identity = sha(lock)
    assert result['lock'] == identity and result['plus_training_inputs'] == 0
    variants = ('canonical',) if stage == 'clean' else ('native', 'retrieval', 'canonical')
    files = {path: sha(path) for path in (lock, report, HERE / 'control_protocol.md')}
    for row in result['rows']:
        for variant in variants:
            receipt = Path(row[variant]['receipt'])
            record = read(receipt)
            assert record['execution'] == identity and record['variant'] == variant and record['case'] == row['case']
            guard = next(parent / 'qualified_start.json' for parent in receipt.parents
                         if (parent / 'qualified_start.json').exists())
            files.update({path: sha(path) for path in (receipt, guard)})
            files.update({receipt.with_name(name): digest for name, digest in record['assets'].items()})
    assert sum(path.name == 'verified.json' for path in files) == result['new_scored_rollouts']
    manifest = {path.relative_to(HERE).as_posix(): hashed for path, hashed in files.items()}
    bundle = HERE / f'{stage}_control_evidence.zip'
    if not bundle.exists():
        with TemporaryDirectory(dir=HERE) as directory:
            temporary = Path(directory) / bundle.name
            with ZipFile(temporary, 'x', compression=ZIP_DEFLATED, compresslevel=6) as archive:
                for name, digest in manifest.items():
                    data = (HERE / name).read_bytes()
                    assert sha256(data).hexdigest() == digest
                    archive.writestr(name, data)
                archive.writestr('SHA256.json', json.dumps(manifest, indent=2) + '\n')
            temporary.replace(bundle)
    with ZipFile(bundle) as archive:
        assert set(archive.namelist()) == set(manifest) | {'SHA256.json'}
        assert json.loads(archive.read('SHA256.json')) == manifest
        assert all(sha256(archive.read(name)).hexdigest() == digest for name, digest in manifest.items())
    publish(HERE, {str(bundle): sha(bundle)}, 'external_camera_canonicalization', f'{stage}_shared_receipt.json',
            reserved_bytes=512_000_000)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('clean', 'fresh'))
    main(parser.parse_args().stage)
