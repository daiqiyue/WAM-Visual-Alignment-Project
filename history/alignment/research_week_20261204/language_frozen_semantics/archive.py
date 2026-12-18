"""Preserve the paired language actions and completion evidence."""

import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from research_week_20261204.camera_geometry_gate.qualify import read, sha
from research_week_20261204.grasp_handoff.archive import publish


HERE = Path(__file__).resolve().parent


def archive():
    base = HERE / 'closedloop_results'
    final = base / 'verified.json'
    output = read(final)
    assert output['scored_rollouts'] == 60 and output['plus_training_inputs'] == 0
    files = {final: sha(final), base / 'paired.csv': sha(base / 'paired.csv')}
    for file, digest in output['sources'].items():
        path = Path(file)
        assert path.is_relative_to(HERE) and sha(path) == digest
        files[path] = digest
        receipt = read(path)
        for name, expected in receipt.get('assets', {}).items():
            data = path.with_name(name)
            assert sha(data) == expected
            files[data] = expected
    assert sum(file.name == 'actions.npy' for file in files) == 60
    manifest = {str(path.relative_to(HERE)): sha_ for path,sha_ in files.items()}
    bundle = base / 'evidence.zip'
    if not bundle.exists():
        with ZipFile(bundle, 'x', ZIP_DEFLATED) as z:
            for path in files:
                z.write(path, path.relative_to(HERE))
            z.writestr('SHA256.json', json.dumps(manifest, indent=2))
    with ZipFile(bundle) as z:
        from hashlib import sha256

        assert set(z.namelist()) == set(manifest) | {'SHA256.json'}
        assert json.loads(z.read('SHA256.json')) == manifest
        assert all(sha256(z.read(name)).hexdigest() == h for name,h in manifest.items())
    publish(base, {str(bundle): sha(bundle)}, 'language_frozen_semantics_dec06',
            'shared_receipt.json', reserved_bytes=512_000_000)


if __name__ == '__main__':
    archive()
