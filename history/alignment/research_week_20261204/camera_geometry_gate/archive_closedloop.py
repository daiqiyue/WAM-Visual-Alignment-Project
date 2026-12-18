"""Preserve the completed camera evaluation and verified numerical trajectories."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from research_week_20261204.grasp_handoff.archive import publish
from .camera_closedloop import ARMS, LOCK, inputs, verify_records
from .matched_viewpoints import OUTPUT
from .qualify import HERE, read, sha


def evidence():
    lock, identity, cases, _, _ = inputs()
    primary, matched = OUTPUT / 'report.json', OUTPUT / 'matched_viewpoints.json'
    assert read(primary)['lock'] == read(matched)['lock'] == identity and read(primary)['scored_trials'] == 240
    assert read(matched)['primary'] == sha(primary)
    journal = Path(lock['reset'])
    files = {path: sha(path) for path in (LOCK, journal, journal.with_name('resets.jsonl'), primary,
                                         HERE / 'camera_candidates.json', HERE / 'closedloop_protocol.md',
                                         HERE / 'camera_closedloop_allocations.psv', HERE / 'clean_reliability.json',
                                         HERE / 'posterior_reliability.json',
                                         OUTPUT / 'paired.csv', matched, OUTPUT / 'camera_modality_readback.json', OUTPUT / 'findings.md')}
    for cid, spec in cases.items():
        arms = verify_records(spec, identity, lock['threshold'])
        assert set(arms) == set(ARMS)
        for arm in arms.values():
            receipt = Path(arm['receipt'])
            job_root = HERE / 'camera_closedloop_runs' / f"GPU_{arm['job']}"
            case_root = job_root / cid
            assert receipt.is_relative_to(case_root)
            for path in (receipt, case_root / 'qualified_start.json'):
                files[path] = sha(path)
            files.update({receipt.with_name(name): digest for name, digest in arm['assets'].items()})
    for pattern in ('GPU_*/completed.json', 'GPU_*/*/infrastructure_error.json'):
        files.update({path: sha(path) for path in (HERE / 'camera_closedloop_runs').glob(pattern)})
    return {path.relative_to(HERE).as_posix(): digest for path, digest in sorted(files.items())}


def archive():
    files = evidence()
    path = OUTPUT / 'verified_camera_panel.zip'
    if not path.exists():
        with TemporaryDirectory(dir=OUTPUT) as directory:
            building = Path(directory) / path.name
            with ZipFile(building, 'x', compression=ZIP_DEFLATED, compresslevel=6) as container:
                for name, digest in files.items():
                    source = HERE / name
                    assert sha(source) == digest
                    container.write(source, arcname=name)
                container.writestr('SHA256.json', json.dumps(files, indent=2) + '\n')
            building.replace(path)
    with ZipFile(path) as container:
        assert set(container.namelist()) == set(files) | {'SHA256.json'}
        assert json.loads(container.read('SHA256.json')) == files
        assert all(sha256(container.read(name)).hexdigest() == digest for name, digest in files.items())
    publish(HERE, {str(path): sha(path)}, 'camera_geometry_gate_closedloop', 'camera_closedloop_shared_receipt.json',
            reserved_bytes=512_000_000)


if __name__ == '__main__':
    archive()
