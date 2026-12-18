"""Check new initialization use since the historical v77 audit without using outcome fields."""

import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sys

import yaml

from v77_confirmation_case_lock.prepare import CASE_FIELDS, FIELDS, PLURAL, PRUNE, ROOT, SHARED, extract, sha
from research_week_20261204.scene_retrieval_alignment.full_panel import read, write


HERE = Path(__file__).resolve().parent
RESERVATION = ROOT / 'alignment/v77_confirmation_case_lock'
MANIFEST = RESERVATION / 'case_manifest.json'
KEYS = tuple(key.encode() for key in FIELDS | PLURAL | CASE_FIELDS)
ROW_TEXT = re.compile(rb'(?<!\d)(?:40|41|42)(?!\d)')


def collect_rows(path):
    found = set()
    if path.suffix == '.csv':
        with path.open(newline='') as stream:
            table = csv.DictReader(stream)
            if not set(table.fieldnames or ()) & (FIELDS | PLURAL | CASE_FIELDS):
                return found
            for row in table:
                extract(row, found)
        return found

    def inspect(raw):
        if not ROW_TEXT.search(raw) or not any(key in raw for key in KEYS):
            return
        if path.suffix in {'.yaml', '.yml'}:
            value = yaml.safe_load(raw)
        else:
            value = json.loads(raw)
        extract(value, found)

    if path.suffix == '.jsonl':
        with path.open('rb') as stream:
            for raw in stream:
                if raw.endswith(b'\n'):
                    inspect(raw)
    else:
        inspect(path.read_bytes())
    return found


def main(output):
    plan = read(MANIFEST)
    raw_history = read(RESERVATION / 'history_inventory.json')
    cutoff = datetime.fromisoformat(plan['utc']).timestamp()
    rows = set(plan['selected_initialization_rows'])
    assert rows == {40, 41, 42} and len(plan['cases']) == 210
    assert not rows.intersection(raw_history['occupied_rows'])
    catalogs = {Path(item['path']).resolve(): item for item in raw_history['catalog_only_exclusions']}
    for path, item in catalogs.items():
        catalog = read(path)
        assert sha(path) == item['sha256'] and catalog['status'] == 'metadata_reservation_only_not_runnable_final'
        assert catalog['new_policy_rollouts'] == catalog['new_GPU_rendering'] == 0
    seen, hits, errors = set(), [], []
    scope = (ROOT/'alignment', ROOT/'phase1', SHARED/'assets/cosmos_visual_alignment')
    for root in scope:
        for folder, dirs, files in os.walk(root, onerror=lambda error: errors.append(str(error)), followlinks=False):
            dirs[:] = [d for d in dirs if d not in PRUNE and d != RESERVATION.name
                       and not d.startswith(('.', 'source_snapshot')) and not (root == ROOT/'phase1' and d == 'assets')]
            for name in files:
                path = Path(folder) / name
                if path.suffix not in {'.json', '.jsonl', '.csv', '.yaml', '.yml'}:
                    continue
                try:
                    stat = path.stat()
                    if stat.st_mtime <= cutoff or not path.is_file():
                        continue
                    real = path.resolve()
                    if real in seen or real in catalogs:
                        continue
                    seen.add(real)
                    if stat.st_size > 64_000_000 and path.suffix not in {'.jsonl', '.csv'}:
                        errors.append(f'{path}: updated metadata too large for single-document parser')
                        continue
                    intersection = collect_rows(path).intersection(rows)
                    if intersection:
                        hits.append(dict(path=str(path), rows=sorted(intersection), sha256=sha(path)))
                except (OSError, ValueError, yaml.YAMLError) as error:
                    errors.append(f'{path}: {type(error).__name__}')
    info = dict(manifest_sha256=sha(MANIFEST), original_identity=plan['identity_sha256'],
                cutoff_utc=plan['utc'], audit_utc=datetime.now(timezone.utc).isoformat(),
                roots=[str(path) for path in scope], audited_recent_metadata=len(seen),
                candidate_rows=sorted(rows), updated_init_row_references=hits, errors=errors,
                audit_status='needs_reference_review' if hits or errors else 'no_recent_row_reference_found',
                new_policy_rollouts=0)
    write(output, info)
    print({k: v for k, v in info.items() if k not in ('updated_init_row_references', 'errors')}, flush=True)
    print(f'{len(hits)} row references, {len(errors)} parsing or filesystem errors', flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
