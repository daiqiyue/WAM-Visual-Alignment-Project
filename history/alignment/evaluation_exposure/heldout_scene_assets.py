"""Plan official arena-asset closure for the fixed Long candidate set."""
import ast
import json
import os
import posixpath
import re
from pathlib import Path, PurePosixPath
import xml.etree.ElementTree as ET
import zipfile
import zlib

from prepare_plus_assets import RangeReader
from v33.common import ROOT, now, sha, write

from .heldout_candidates import OUTPUT
from .inventory import OUT

VENDOR = ROOT / 'alignment/vendor/LIBERO-plus/libero/libero'
OFFICIAL = ROOT / 'alignment/evidence/plus_asset_inventory.json'
FILE_FIELDS = {'file', 'fileup', 'filedown', 'fileleft', 'fileright', 'filefront', 'fileback'}


def arena_roots(cases):
    classes = {}
    for path in (VENDOR / 'envs/problems').glob('*.py'):
        for node in ast.parse(path.read_text()).body:
            if not isinstance(node, ast.ClassDef):
                continue
            for mapping in (part for part in ast.walk(node) if isinstance(part, ast.Dict)):
                for key, value in zip(mapping.keys, mapping.values):
                    if isinstance(key, ast.Constant) and key.value == 'scene_xml' and isinstance(value, ast.Constant):
                        classes[node.name.casefold()] = value.value
    output = {}
    for row in cases:
        bddl = Path(row['bddl'])
        assert sha(bddl) == row['bddl_sha256']
        problem = re.search(r'\(problem\s+([^\s)]+)', bddl.read_text())[1].casefold()
        assert problem in classes, (problem, bddl)
        output.setdefault(classes[problem], []).append(row.get('official_id', f"clean_{row['task_index']}_{row['init_state_id']}"))
    return output


def dependencies(name, data):
    document = ET.fromstring(data)
    compiler = document.find('compiler')
    attrs = compiler.attrib if compiler is not None else {}
    for node in document.iter():
        for field, reference in node.attrib.items():
            if field not in FILE_FIELDS:
                continue
            directory = ''
            if node.tag == 'mesh':
                directory = attrs.get('meshdir', attrs.get('assetdir', ''))
            elif node.tag == 'texture':
                directory = attrs.get('texturedir', attrs.get('assetdir', ''))
            relative = posixpath.normpath(posixpath.join(posixpath.dirname(name), directory, reference))
            assert relative not in ('.', '..') and not relative.startswith(('/', '../'))
            yield relative


def archive_info():
    inventory = json.loads(OFFICIAL.read_text())
    item = next(row for row in inventory['files'] if row['name'] == 'assets.zip')
    url = f"https://huggingface.co/datasets/{inventory['repo_id']}/resolve/{inventory['revision']}/assets.zip"
    return inventory, item, url


def indexed(archive):
    lookup = {}
    for info in archive.infolist():
        parts = PurePosixPath(info.filename).parts
        if 'assets' in parts and not info.is_dir():
            key = '/'.join(parts[parts.index('assets') + 1:])
            assert key not in lookup, key
            lookup[key] = info
    return lookup


def classify(archive, lookup, roots):
    records = {}

    def visit(name):
        if name in records:
            return
        info = lookup[name]
        local = VENDOR / 'assets' / name
        state = 'missing'
        data = None
        if local.is_file():
            exists = local.read_bytes()
            if len(exists) == info.file_size and zlib.crc32(exists) & 0xffffffff == info.CRC:
                state, data = 'present_crc_exact', exists
            else:
                state = 'present_different_preserve'
        record = dict(state=state, archive_bytes=info.file_size, CRC32=info.CRC, dependencies=[])
        records[name] = record
        if name.endswith('.xml'):
            verified = data if data is not None else archive.read(info)
            record['dependencies'] = sorted(set(dependencies(name, verified)))
            for dependency in record['dependencies']:
                visit(dependency)

    for root in roots:
        visit(root)
    return records


def main():
    job = os.environ['SLURM_JOB_ID']
    manifest = json.loads(OUTPUT.read_text())
    roots = arena_roots(manifest['ood'] + manifest['clean'])
    assert 'scenes/livxml/liv_table_CliffDesert006_DISP_VAR2_HIRES_bg_Marble01_REFL_3K.xml' in roots
    assert 'scenes/lights/kitchen_light_sync_modified_199.xml' in roots
    path = OUT / f'heldout_scene_closure_CPU_{job}.json'
    result = dict(utc=now(), status='started_metadata_and_XML_only', candidate_sha256=sha(OUTPUT),
        official_inventory_sha256=sha(OFFICIAL), arena_case_index=roots,
        direct_missing_arenas=[name for name in roots if not (VENDOR / 'assets' / name).is_file()], assets_written=0)
    write(path, result)
    inventory, item, url = archive_info()
    reader = RangeReader(url, item['size'])
    try:
        with zipfile.ZipFile(reader) as archive:
            records = classify(archive, indexed(archive), sorted(roots))
        result.update(status='finished_official_scene_closure_audit', revision=inventory['revision'],
            archive_reference_sha256=item['lfs']['sha256'], files=records,
            missing_asset_bytes=sum(row['archive_bytes'] for row in records.values() if row['state']=='missing'),
            conflicting_existing=[key for key, row in records.items() if row['state']=='present_different_preserve'])
    except Exception as error:
        result.update(status='metadata_or_closure_failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        result['http_bytes_received'] = reader.downloaded
        write(path, result)
    print({key: result[key] for key in ('status', 'direct_missing_arenas', 'missing_asset_bytes', 'http_bytes_received')})


if __name__ == '__main__':
    main()
