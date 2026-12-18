"""Preserve the independently scored camera panel under the course storage cap."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
import json
import os

from .landmark_camera_confirm import ARMS, EXECUTION, HERE, OUT, RUNS
from .qualify import read, sha, write
from ..grasp_handoff.archive import publish


def archive():
    result, plan = read(OUT), read(EXECUTION)
    assert result['lock'] == sha(EXECUTION) and result['actual_trajectories'] == 180
    assert result['plus_training_inputs'] == plan['plus_training_inputs'] == 0
    assert {row['case'] for row in result['rows']} == plan['cases'].keys()
    files = {OUT: sha(OUT), EXECUTION: result['lock'], Path(__file__): sha(Path(__file__))}
    for row in result['rows']:
        for arm in ARMS:
            receipt = Path(row['receipts'][arm])
            assert receipt.is_relative_to(RUNS) and receipt not in files
            meta = read(receipt)
            assert meta['execution'] == result['lock'] and meta['condition'] == arm and meta['case'] == row['case']
            assert int(meta['success']) == row[arm] and meta['checkpoint'] == plan['checkpoint']['digest']
            files[receipt] = sha(receipt)
            for name, checksum in meta['assets'].items():
                asset = receipt.with_name(name)
                assert sha(asset) == checksum, asset
                files[asset] = checksum
    out = HERE / f"landmark_camera_archive_CPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    bundle = out / 'evidence.zip'
    with ZipFile(bundle, 'x', ZIP_DEFLATED) as handle:
        index = {str(path.relative_to(HERE)): digest for path, digest in files.items()}
        for path in files:
            handle.write(path, str(path.relative_to(HERE)))
        handle.writestr('SHA256.json', json.dumps(index, indent=2))
    with ZipFile(bundle) as handle:
        assert handle.testzip() is None
    proof = out / 'verified.json'
    write(proof, dict(result=sha(OUT), lock=sha(EXECUTION), trajectories=result['actual_trajectories'],
                      archive_sha256=sha(bundle), members=len(index)))
    publish(out, {str(path): sha(path) for path in (bundle, proof)}, 'landmark_camera_independent_confirmation',
            'shared_receipt.json', reserved_bytes=512_000_000)


if __name__ == '__main__':
    archive()
