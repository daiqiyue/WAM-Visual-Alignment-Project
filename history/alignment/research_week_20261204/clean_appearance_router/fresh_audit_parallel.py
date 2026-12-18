"""Audit updated case metadata in parallel, saving an inventory for each directory."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import os
from pathlib import Path

import yaml

from v77_confirmation_case_lock.prepare import PRUNE, ROOT, SHARED
from .fresh_case_audit import MANIFEST, RESERVATION, collect_rows, read, sha, write


SUFFIXES = {'.json','.jsonl','.csv','.yaml','.yml'}


def eligible_directory(name,root):
    return (name not in PRUNE and name != RESERVATION.name and not name.startswith(('.','source_snapshot'))
            and not (root == ROOT/'phase1' and name == 'assets'))


def scan(section,root,recursive,cutoff,rows,catalogs):
    total, hits, errors = 0, [], []
    for folder, directories, files in os.walk(section,followlinks=False,onerror=lambda error: errors.append(str(error))):
        directories[:] = [name for name in directories if recursive and eligible_directory(name,root)]
        for name in files:
            path = Path(folder)/name
            if path.suffix not in SUFFIXES:
                continue
            try:
                stat = path.stat()
                if stat.st_mtime <= cutoff:
                    continue
                if path in catalogs or (path.is_symlink() and path.resolve() in catalogs):
                    continue
                total += 1
                if stat.st_size > 64_000_000 and path.suffix not in {'.jsonl','.csv'}:
                    errors.append(f'{path}: updated metadata too large for single-document parser')
                    continue
                occupied = collect_rows(path).intersection(rows)
                if occupied:
                    hits.append(dict(path=str(path),rows=sorted(occupied),sha256=sha(path)))
            except (OSError,ValueError,yaml.YAMLError) as error:
                errors.append(f'{path}: {type(error).__name__}')
    return dict(path=str(section),audited_recent_metadata=total,updated_init_row_references=hits,errors=errors)


def main(output):
    manifest = read(MANIFEST)
    historical = read(RESERVATION/'history_inventory.json')
    rows = set(manifest['selected_initialization_rows'])
    assert rows == {40,41,42} and not rows.intersection(historical['occupied_rows'])
    catalogs = {Path(item['path']).resolve():item['sha256'] for item in historical['catalog_only_exclusions']}
    for path,digest in catalogs.items():
        catalog = read(path)
        assert sha(path) == digest and catalog['status'] == 'metadata_reservation_only_not_runnable_final'
        assert catalog['new_policy_rollouts'] == catalog['new_GPU_rendering'] == 0
    scope = (ROOT/'alignment',ROOT/'phase1',SHARED/'assets/cosmos_visual_alignment')
    cutoff = datetime.fromisoformat(manifest['utc']).timestamp()
    sections = []
    for root in scope:
        sections.append((root,root,False))
        with os.scandir(root) as entries:
            sections.extend((Path(entry.path),root,True) for entry in entries
                            if entry.is_dir(follow_symlinks=False) and eligible_directory(entry.name,root))
    pieces = output.with_suffix('')
    pieces.mkdir(exist_ok=False)
    references, errors, count = [], [], 0

    def process(item):
        index,(section,root,recursive) = item
        result = scan(section,root,recursive,cutoff,rows,catalogs)
        artifact = pieces/f'section_{index:04d}.json'
        write(artifact,result)
        return result

    with ThreadPoolExecutor(max_workers=4) as executor:
        for result in executor.map(process,enumerate(sections)):
            references.extend(result['updated_init_row_references'])
            errors.extend(result['errors'])
            count += result['audited_recent_metadata']
    evidence = {str(path):sha(path) for path in sorted(pieces.glob('section_*.json'))}
    assert len(evidence) == len(sections)
    info = dict(manifest_sha256=sha(MANIFEST),original_identity=manifest['identity_sha256'],
                cutoff_utc=manifest['utc'],audit_utc=datetime.now(timezone.utc).isoformat(),
                roots=list(map(str,scope)),audited_recent_metadata=count,candidate_rows=sorted(rows),
                updated_init_row_references=references,errors=errors,sections=evidence,
                audit_status='needs_reference_review' if references or errors else 'no_recent_row_reference_found',
                new_policy_rollouts=0)
    write(output,info)
    print(count,'metadata files;',len(references),'row references;',len(errors),'unreadable',flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    main(parser.parse_args().output)
