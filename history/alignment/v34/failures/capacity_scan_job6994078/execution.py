"""Locate actual execution attempts while preserving failed training evidence."""
import json
from pathlib import Path
from .common import BASE


def manifest():
    path = BASE / 'execution_manifest.json'
    return json.loads(path.read_text()) if path.exists() else {'recoveries': {}}


def recovery(arm):
    return manifest()['recoveries'].get(arm)


def execution_base(arm):
    entry = recovery(arm)
    return Path(entry['base']) if entry else BASE


def output_path(arm, stop):
    mode = 'warm_baseline' if arm == 'baseline' else 'warm_theia'
    return execution_base(arm) / 'outputs' / f'{arm}_full_to{stop:05d}_attempt0' / mode / 'seed0'


def read_status(path):
    path = Path(path)
    if not path.exists():
        return {'status': 'not run'}
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return {'status': 'unreadable', 'metadata_path': str(path)}


def complete_lines(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_bytes().rpartition(b'\n')[0].splitlines() if line.strip()]


def segment_sources(arm, stop):
    """The failed prefix ends at the recovered checkpoint. Replay replaces its suffix."""
    entry = recovery(arm)
    completed = entry.get('completed_segment_sources', {}).get(str(stop)) if entry else None
    if completed is not None:
        return [(Path(item['output']), item['through_step']) for item in completed]
    sources = []
    if entry and stop == entry['stop']:
        prefix = entry.get('prefix_sources', [dict(output=entry['failed_output'], through_step=entry['restore_step'])])
        sources.extend((Path(item['output']), item['through_step']) for item in prefix)
    sources.append((output_path(arm, stop), stop))
    return sources


def segment_rows(arm, stop, filename='updates.jsonl'):
    rows = []
    for directory, maximum in segment_sources(arm, stop):
        rows.extend(row for row in complete_lines(directory / filename) if row['step'] <= maximum)
    return rows
