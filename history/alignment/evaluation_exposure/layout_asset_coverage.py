"""Find available custom-object files for the pinned official Long layouts."""
import ast
import csv
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

from v33.common import sha, write

from .inventory import OUT, REGISTRY


def object_asset_paths(source):
    paths = {}
    for definition in ast.parse(source.read_text()).body:
        if not isinstance(definition, ast.ClassDef):
            continue
        names = {node.value for node in ast.walk(definition) if isinstance(node, ast.Constant)
                 and isinstance(node.value, str) and node.value.startswith('assets/new_objects/')
                 and node.value.endswith('.xml')}
        if names:
            (name,) = names
            category = '_'.join(re.sub(r'([A-Z0-9])', r' \1', definition.name).split()).lower()
            paths[category] = name
    return paths


def missing_files(package, entry):
    pending = [package / entry]
    visited = set()
    missing = []
    while pending:
        path = pending.pop()
        if path in visited:
            continue
        visited.add(path)
        if not path.is_file():
            missing.append(str(path))
            continue
        if path.suffix != '.xml':
            continue
        tree = ET.parse(path).getroot()
        compiler = tree.find('compiler')
        attrs = compiler.attrib if compiler is not None else {}
        for node in tree.iter():
            prefix = {'mesh': 'meshdir', 'texture': 'texturedir'}.get(node.tag)
            directory = attrs.get(prefix, attrs.get('assetdir', '')) if prefix else ''
            for key in ('file', 'fileup', 'filedown', 'fileleft', 'fileright', 'filefront', 'fileback'):
                if key in node.attrib:
                    pending.append(Path(__import__('os').path.normpath(path.parent / directory / node.attrib[key])))
    return sorted(missing)


def main():
    package = REGISTRY.parents[1]
    object_source = package / 'envs/objects/custom_objects.py'
    asset_by_object = object_asset_paths(object_source)
    registry = json.loads(REGISTRY.read_text())['libero_10']
    prior_audit = json.loads((OUT / 'layout_state_load_completed.json').read_text())
    base_tasks = prior_audit['base_state']
    domestic = {name: missing_files(package, path) for name, path in asset_by_object.items()}
    rows = []
    for variant in registry:
        if variant['category'] != 'Objects Layout':
            continue
        name = variant['name']
        (task,) = (task for task in base_tasks if name.startswith(task + '_'))
        bddl = package / 'bddl_files/libero_10' / (name + '.bddl')
        blocks = re.findall(r'\(:(?:objects|fixtures)\s+([^()]*)\)', bddl.read_text())
        assert len(blocks) == 2, bddl
        categories = set(re.findall(r'\s-\s+([\w-]+)', '\n'.join(blocks)))
        custom = sorted(categories & asset_by_object.keys())
        missing = sorted({f for kind in custom for f in domestic[kind]})
        rows.append(dict(official_id=variant['id'], name=name, task=task,
                         custom_object_categories=custom, missing_custom_object_files=missing,
                         local_custom_object_files_complete=not missing))
    assert len(rows) == 312
    path = OUT / 'layout_custom_asset_coverage.csv'
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = dict(total=len(rows), complete=sum(row['local_custom_object_files_complete'] for row in rows),
                  task_counts={task: sum(row['task'] == task and row['local_custom_object_files_complete']
                                        for row in rows) for task in base_tasks},
                  source_sha256=sha(__file__), object_source_sha256=sha(object_source),
                  registry_sha256=sha(REGISTRY), csv_sha256=sha(path),
                  scope='Static custom-object XML and referenced local file check. Other scene assets and physics sufficiency not verified.')
    write(OUT / 'layout_custom_asset_coverage.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
