"""Size the official files needed for two independently held-out layouts."""

from hashlib import sha256
import os
from pathlib import Path, PurePosixPath
from zipfile import ZipFile
import zlib

from ..camera_geometry_gate.qualify import read, sha, write
from ..heldout_reporting.layout_dependencies import archive_info, classify, indexed, RangeReader, ASSETS, CAP, RESERVED
from ..grasp_handoff.archive import publish


HERE = Path(__file__).resolve().parent
CAPACITY = HERE / 'fresh_capacity_7603026.json'
LATEST_STORAGE = HERE / 'visual_shared_receipt.json'
PLAN = HERE / 'fresh_layout_asset_plan.json'
STAGE = HERE / 'fresh_layout_assets'


def plan():
    audit = read(CAPACITY)
    assert audit['policy_rollouts'] == audit['plus_training_inputs'] == 0 and not audit['touched_scores']
    missing_layouts = audit['layout_shortfall_dependencies']
    assert set(missing_layouts) == {'7'}
    candidates = missing_layouts['7']
    assert sorted(c['case']['official_id'] for c in candidates) == [2048, 2049]
    assert len({c['case']['raw_float64_sha256'] for c in candidates}) == 2
    roots = sorted({asset for c in candidates for asset in c['roots']})
    inventory, item, url = archive_info()
    with RangeReader(url, item['size']) as stream, ZipFile(stream) as package:
        closure = classify(package, indexed(package), roots)
    missing = {name: r for name, r in closure.items() if r['state'] == 'missing'}
    payload = sum(r['archive_bytes'] for r in missing.values())
    upper = payload + 16384 * len(missing) + 1_000_000
    stored = read(LATEST_STORAGE)['after']
    write(PLAN, dict(capacity_audit=sha(CAPACITY), storage_receipt=sha(LATEST_STORAGE), chosen=candidates,
           roots=roots, files=missing, archive_sha256=item['lfs']['sha256'], revision=inventory['revision'],
           payload_bytes=payload, conservative_bytes=upper, fits_last_measured_storage=stored+RESERVED+upper<CAP,
           last_measured_storage=stored, scores_used=0, policy_rollouts=0, plus_training_inputs=0))
    print('Fresh layout dependency plan', len(missing), 'files and', payload,
          'payload bytes; fits last measured storage', stored+RESERVED+upper<CAP, flush=True)


def install():
    selected = read(PLAN)
    assert selected['capacity_audit'] == sha(CAPACITY) and selected['fits_last_measured_storage']
    assert selected['scores_used'] == selected['policy_rollouts'] == selected['plus_training_inputs'] == 0
    inventory, item, url = archive_info()
    assert inventory['revision'] == selected['revision'] and item['lfs']['sha256'] == selected['archive_sha256']
    STAGE.mkdir(exist_ok=True)
    copied = {}
    with RangeReader(url, item['size']) as stream, ZipFile(stream) as package:
        names = indexed(package)
        referenced = classify(package, names, selected['roots'])
        expected = selected['files']
        assert all(referenced[p]['archive_bytes'] == r['archive_bytes']
                   and referenced[p]['CRC32'] == r['CRC32'] for p,r in expected.items())
        for name in sorted(expected, key=lambda p: names[p].header_offset):
            relative = PurePosixPath(name)
            assert not relative.is_absolute() and '..' not in relative.parts
            path = STAGE / name
            present = ASSETS / name
            if present.is_file():
                assert referenced[name]['state'] == 'present_crc_exact'
                continue
            blob = package.read(names[name])
            assert len(blob) == expected[name]['archive_bytes'] and zlib.crc32(blob) & 0xffffffff == expected[name]['CRC32']
            content_sha = sha256(blob).hexdigest()
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                assert sha(path) == content_sha
            else:
                with path.open('xb') as f:
                    f.write(blob)
            copied[str(path)] = content_sha
    if copied:
        publish(STAGE, copied, 'grasp_frame_fresh_layout_dec06', 'shared_receipt.json', reserved_bytes=RESERVED)
    for p, checksum in copied.items():
        staged = Path(p)
        active = ASSETS / staged.relative_to(STAGE)
        active.parent.mkdir(parents=True, exist_ok=True)
        if not os.path.lexists(active):
            active.symlink_to(staged.resolve())
        assert sha(active) == checksum
    from ..heldout_reporting.layout_dependencies import missing_local

    assert not missing_local(selected['roots'])
    write(HERE / 'fresh_layout_assets_verified.json', dict(plan=sha(PLAN), files=copied,
            source_revision=selected['revision'], policy_rollouts=0, plus_training_inputs=0))


if __name__ == '__main__':
    from argparse import ArgumentParser

    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', nargs='?', default='plan', choices=('plan','install'))
    {'plan':plan,'install':install}[parser.parse_args().mode]()
