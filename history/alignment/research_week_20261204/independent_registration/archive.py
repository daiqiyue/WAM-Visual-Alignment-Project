"""Preserve the numeric evidence for one fully verified training order."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from research_week_20261204.camera_geometry_gate.qualify import read, sha
from research_week_20261204.grasp_handoff.archive import publish

from .reserve import ARMS, HERE, MANIFEST, RESERVATION
from .run import LOCK, inputs


def archive(order):
    lock, identity = inputs()
    folder = HERE / f'results_{order}'
    score = folder / 'verified.json'
    result = read(score)
    assert result['lock'] == identity and set(result['per_order']) == {str(order)}
    assert result['scored_rollouts'] == len(lock['records']) * len(ARMS) == 560
    target = HERE / f'order_{order}_control_evidence.zip'
    sources = [LOCK, HERE / 'protocol.md', score, folder / 'findings.md', folder / 'paired_cases.csv']
    if order == 0:
        sources.extend((RESERVATION, MANIFEST))
        sources.extend(Path(path) for path in lock['sources'] if path.endswith('/verified.json') and 'qualified_GPU_' in path)
    files = {path: sha(path) for path in sources}
    for row in result['rows']:
        assert row['case'] in lock['records'] and row['order'] == order
        for arm in ARMS:
            receipt = Path(row['receipts'][arm])
            proof = read(receipt)
            assert proof['case'] == row['case'] and proof['condition'] == arm and proof['execution'] == identity
            files[receipt] = sha(receipt)
            files.update({receipt.with_name(name): digest for name, digest in proof['assets'].items()})
            reset = receipt.parents[2 if arm == 'registered' else 1] / 'qualified_start.json'
            start = read(reset)
            assert start['first'] == start['second'] == proof['first']
            files[reset] = sha(reset)
    manifest = {str(path.absolute().relative_to(HERE)): digest for path, digest in files.items()}
    if not target.exists():
        with TemporaryDirectory(dir=HERE) as temp:
            pending = Path(temp) / target.name
            with ZipFile(pending, 'x', ZIP_DEFLATED, compresslevel=6) as bundle:
                for name, digest in manifest.items():
                    raw = (HERE / name).read_bytes()
                    assert sha256(raw).hexdigest() == digest
                    bundle.writestr(name, raw)
                bundle.writestr('SHA256.json', json.dumps(manifest, indent=2))
            pending.replace(target)
    with ZipFile(target) as bundle:
        assert set(bundle.namelist()) == set(manifest) | {'SHA256.json'}
        assert json.loads(bundle.read('SHA256.json')) == manifest
        assert all(sha256(bundle.read(name)).hexdigest() == digest for name, digest in manifest.items())
    publish(HERE, {str(target): sha(target)}, 'independent_registration_dec06',
            f'shared_order_{order}.json', reserved_bytes=512_000_000)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('order', type=int, choices=(0, 1, 2))
    archive(parser.parse_args().order)
