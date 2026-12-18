"""Stage only the official dependencies needed to fill confirmatory layout shortfalls."""

from argparse import ArgumentParser
import ast
import csv
import hashlib
import os
from pathlib import Path, PurePosixPath
from unittest.mock import patch
from zipfile import ZipFile
import zlib

import numpy as np

from evaluation_exposure.heldout_candidates import case_record
from evaluation_exposure.heldout_scene_assets import VENDOR, archive_info, arena_roots, classify, dependencies, indexed
from evaluation_exposure.layout_asset_coverage import object_asset_paths
from evaluation_exposure.smoke_layout_reset import digest_array
from prepare_plus_assets import RangeReader
from research_week_20261204.camera_geometry_gate.qualify import read, sha, write
from research_week_20261204.grasp_handoff.archive import publish
from research_week_20261204.independent_registration import reserve as earlier
from research_week_20261204.joint_action_selection.preserve import CAP, TEAM, disk_use
from v33.common import digest

from . import confirmatory_capacity as capacity


HERE = Path(__file__).resolve().parent
STAGE = HERE / 'layout_stage'
ASSETS = VENDOR / 'assets'
CHOICE = HERE / 'post_route_layout_selection.json'
FETCH = HERE / 'post_route_layout_fetch.json'
READY = HERE / 'post_route_layout_assets_verified.json'
DERIVED = HERE / 'post_route_layout_inventory.csv'
RESERVED = 512_000_000


def missing_local(roots):
    verified = {}

    def visit(name):
        if name in verified:
            return
        path = ASSETS / name
        verified[name] = path.is_file()
        if verified[name] and name.endswith('.xml'):
            for child in dependencies(name,path.read_bytes()):
                visit(child)

    for name in roots:
        visit(name)
    return sorted(k for k,v in verified.items() if not v)


def select():
    metadata = read(capacity.OUTPUT)
    targets = {int(r['task']) for r in metadata['asset_or_case_capacity_shortfalls'] if r['category'] == capacity.LAYOUT}
    assert targets and not metadata['sealed'] and not CHOICE.exists()
    assert len(targets) == len(metadata['asset_or_case_capacity_shortfalls'])
    with earlier.INVENTORY.open(newline='') as f:
        by_row = list(csv.DictReader(f))
    with earlier.ASSET_COVERAGE.open(newline='') as f:
        coverage = {r['name']:r for r in csv.DictReader(f)}
    past = earlier.HERE / 'execution.json'
    seen, _, seen_states, scan = capacity.exposed_variants(by_row, read(earlier.RESERVATION), read(past))
    assert len(seen) >= metadata['recorded_variant_count']
    object_source = VENDOR / 'envs/objects/custom_objects.py'
    asset_by_object = object_asset_paths(object_source)
    for r in by_row:
        if r['category'] != capacity.LAYOUT or r['name'] not in seen:
            continue
        path = Path(r['official_initial_states'])
        if path.is_file():
            state = capacity.states(str(path),True)[0]
            seen_states.update((digest(state.tolist()),digest_array(np.asarray(state,dtype=np.float64))))
    result = {}
    roots = set()
    missing = set()
    for task in sorted(targets):
        options = []
        for r in by_row:
            name = r['name']
            if int(r['base_task_index']) != task or r['category'] != capacity.LAYOUT or name in seen:
                continue
            if not Path(r['bddl']).is_file() or not Path(r['official_initial_states']).is_file():
                continue
            if r['official_reshape_one_state'] != 'True':
                continue
            current = capacity.states(r['official_initial_states'], True)
            row = current[0]
            physical = digest_array(np.asarray(row,dtype=np.float64))
            if physical in seen_states or digest(row.tolist()) in seen_states:
                continue
            case = earlier.specification(case_record(r,0,current,seen), current)
            old = coverage[name]
            models = {str(Path(asset_by_object[kind]).relative_to('assets'))
                      for kind in ast.literal_eval(old['custom_object_categories'])}
            candidate_roots = set(arena_roots([case])) | models
            options.append(dict(case=case, roots=sorted(candidate_roots), missing=missing_local(candidate_roots)))
        assert len(options) >= 2, (task,len(options))
        chosen, distinct = [], set()
        for _ in range(2):
            selected = min((r for r in options if r['case']['raw_float64_sha256'] not in distinct),
                           key=lambda r: (len(set(r['missing'])-missing),
                               abs(r['case']['difficulty']-3), digest(['layout-assets-sealed',r['case']['name']])))
            chosen.append(selected)
            distinct.add(selected['case']['raw_float64_sha256'])
            roots.update(selected['roots'])
            missing.update(selected['missing'])
        result[str(task)] = chosen
    write(CHOICE, dict(capacity=sha(capacity.OUTPUT), prior_execution=sha(past), exposure_files=scan, candidates=result,
                       roots=sorted(roots), missing_roots_or_children=missing_local(roots),
                       recorded_variant_count=len(seen), policy_scores_read=0, scored_rollouts=0))
    print('Independently selected official layouts', {k:[r['case']['official_id'] for r in v] for k,v in result.items()}, flush=True)


def install():
    plan = read(CHOICE)
    assert plan['capacity'] == sha(capacity.OUTPUT) and plan['scored_rollouts'] == 0
    inventory, item, url = archive_info()
    stream = RangeReader(url,item['size'])
    copied = {}
    STAGE.mkdir(exist_ok=True)
    try:
        with ZipFile(stream) as archive:
            lookup = indexed(archive)
            closure = classify(archive, lookup, plan['roots'])
            missing = {k:v for k,v in closure.items() if v['state']=='missing'}
            preserved = sorted(k for k,v in closure.items() if v['state']=='present_different_preserve')
            needed = sum(r['archive_bytes']+16384 for r in missing.values())
            write(FETCH, dict(selection=sha(CHOICE), upstream_archive_sha256=item['lfs']['sha256'],
                              revision=inventory['revision'], asset_files=closure, needed_bytes=needed,
                              different_existing_preserved=preserved))
            occupied = disk_use(TEAM)
            assert occupied + needed + RESERVED + 1_000_000 < CAP, (occupied,needed,RESERVED,CAP)
            for name, record in missing.items():
                relative = PurePosixPath(name)
                assert not relative.is_absolute() and '..' not in relative.parts
                data = archive.read(lookup[name])
                assert len(data)==record['archive_bytes'] and zlib.crc32(data)&0xffffffff==record['CRC32']
                path = STAGE/name
                path.parent.mkdir(parents=True,exist_ok=True)
                digest_hex = hashlib.sha256(data).hexdigest()
                if path.exists():
                    assert sha(path) == digest_hex
                else:
                    with path.open('xb') as f:
                        f.write(data)
                copied[str(path)] = digest_hex
        if copied:
            publish(STAGE,copied,'post_route_holdout_layout_assets','shared_receipt.json',reserved_bytes=RESERVED)
        for name in missing:
            active = ASSETS/name
            active.parent.mkdir(parents=True,exist_ok=True)
            if not os.path.lexists(active):
                active.symlink_to((STAGE/name).resolve())
            assert sha(active)==copied[str(STAGE/name)]
    finally:
        stream.close()
    assert not missing_local(plan['roots'])
    allowed = {r['case']['name'] for c in plan['candidates'].values() for r in c}
    with earlier.ASSET_COVERAGE.open(newline='') as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        if r['name'] in allowed:
            r['local_custom_object_files_complete'] = 'True'
    with DERIVED.open('x',newline='') as f:
        out = csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    write(READY, dict(selection=sha(CHOICE), fetched=sha(FETCH), derived_inventory=sha(DERIVED),
                      valid_layouts=len(allowed), downloaded_files=len(copied), payload_bytes=sum((Path(p).stat().st_size) for p in copied),
                      upstream_bytes_received=stream.downloaded, scored_rollouts=0, original_assets_replaced=0))
    print('New layouts available',len(allowed),'new files',len(copied),flush=True)
    with patch.object(earlier,'ASSET_COVERAGE',DERIVED), patch.multiple(
        capacity, OUTPUT=HERE/'post_route_capacity_after_assets.json', SEALED=HERE/'post_route_reservation_after_assets.json'
    ):
        capacity.main()


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('select','install'))
    {'select':select,'install':install}[cli.parse_args().stage]()
