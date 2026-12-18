"""Audit and fetch only the new official scene dependencies needed for this panel."""

from argparse import ArgumentParser
import hashlib
import os
from pathlib import Path, PurePosixPath
from zipfile import ZipFile
import zlib

from evaluation_exposure.heldout_scene_assets import VENDOR, archive_info, arena_roots, classify, dependencies, indexed
from prepare_plus_assets import RangeReader
from research_week_20261204.camera_geometry_gate.qualify import read, sha, write
from research_week_20261204.grasp_handoff.archive import publish
from research_week_20261204.joint_action_selection.preserve import CAP, TEAM, disk_use

from .qualify import checked_reservation
from .reserve import HERE, RESERVATION


LOCAL = HERE / 'local_scene_audit.json'
PLAN = HERE / 'scene_download_plan.json'
RECEIPT = HERE / 'scene_assets_verified.json'
STAGE = HERE / 'scene_download'
ASSETS = VENDOR / 'assets'
RESERVED = 512_000_000


def declared_roots():
    selection = checked_reservation()
    first = list(selection['anchors'].values()) + [rows[0] for rows in selection['alternatives'].values()]
    return arena_roots(first)


def missing_local(roots):
    files = {}

    def visit(name):
        if name in files:
            return
        path = ASSETS / name
        files[name] = path.is_file()
        if files[name] and name.endswith('.xml'):
            for child in dependencies(name, path.read_bytes()):
                visit(child)

    for name in roots:
        visit(name)
    return [name for name, exists in sorted(files.items()) if not exists]


def local():
    assert not LOCAL.exists()
    roots = declared_roots()
    holes = missing_local(roots)
    write(LOCAL, dict(reservation=sha(RESERVATION), root_cases=roots, root_count=len(roots), missing=holes))
    print('Local primary scene closure', len(roots), 'roots', len(holes), 'currently missing files', flush=True)


def validated(path, record):
    payload = path.read_bytes()
    assert len(payload) == record['archive_bytes'] and zlib.crc32(payload) & 0xffffffff == record['CRC32'], path
    return hashlib.sha256(payload).hexdigest()


def install():
    audit = read(LOCAL)
    assert audit['reservation'] == sha(RESERVATION) and audit['root_cases'] == declared_roots()
    assert not RECEIPT.exists()
    inventory, item, url = archive_info()
    reader = RangeReader(url, item['size'])
    copied = {}
    STAGE.mkdir(exist_ok=True)
    try:
        with ZipFile(reader) as archive:
            catalog = indexed(archive)
            if PLAN.exists():
                plan = read(PLAN)
                assert plan['reservation'] == sha(RESERVATION) and plan['revision'] == inventory['revision']
                closure = plan['closure']
            else:
                closure = classify(archive, catalog, sorted(audit['root_cases']))
                write(PLAN, dict(reservation=sha(RESERVATION), revision=inventory['revision'],
                                 upstream_archive_sha256=item['lfs']['sha256'], closure=closure))
            missing = {name: row for name, row in closure.items() if row['state'] == 'missing'}
            new_bytes = sum(row['archive_bytes'] + 4096 for row in missing.values())
            assert disk_use(TEAM) + new_bytes + RESERVED + 1_000_000 < CAP, (new_bytes, CAP)
            for name, entry in missing.items():
                relative = PurePosixPath(name)
                assert not relative.is_absolute() and '..' not in relative.parts
                stage = STAGE / name
                stage.parent.mkdir(parents=True, exist_ok=True)
                if not stage.exists():
                    payload = archive.read(catalog[name])
                    assert len(payload) == entry['archive_bytes'] and zlib.crc32(payload) & 0xffffffff == entry['CRC32']
                    with stage.open('xb') as handle:
                        handle.write(payload)
                copied[str(stage)] = validated(stage, entry)
        if copied:
            publish(STAGE, copied, 'independent_registration_dec06/plus_scenes',
                    'published_scene_assets.json', reserved_bytes=RESERVED)
        for name, entry in missing.items():
            stage = STAGE / name
            current = ASSETS / name
            current.parent.mkdir(parents=True, exist_ok=True)
            if not os.path.lexists(current):
                current.symlink_to(stage.resolve())
            assert validated(current, entry) == copied[str(stage)]
        holes = missing_local(audit['root_cases'])
        assert not holes, holes
        write(RECEIPT, dict(reservation=sha(RESERVATION), plan=sha(PLAN), root_count=audit['root_count'],
                            new_files=len(copied), payload_bytes=sum(row['archive_bytes'] for row in missing.values()),
                            http_bytes_received=reader.downloaded, no_existing_files_replaced=True))
        print('Verified official scene closure', len(copied), 'new files', 'received', reader.downloaded, flush=True)
    finally:
        reader.close()


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('local', 'install'))
    {'local': local, 'install': install}[parser.parse_args().stage]()
