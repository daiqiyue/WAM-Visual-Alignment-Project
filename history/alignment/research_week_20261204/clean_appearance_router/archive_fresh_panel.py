"""Store the complete verified comparison in the course archive under the shared cap."""

import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory

from research_week_20261204.grasp_handoff.archive import publish
from research_week_20261204.scene_retrieval_alignment.full_panel import read, sha
from .fresh_panel_plan import ARMS, HERE, LOCK


def pack(result):
    analysis = read(result / 'analysis.json')
    table = result / 'paired_cases.csv'
    with table.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len({row['case'] for row in rows}) == 210
    assert analysis['coverage']['verified_arms'] == dict.fromkeys(ARMS, 210)
    panel_hash = sha(LOCK)
    assert analysis['coverage']['plan'] == panel_hash and analysis['case_table'] == sha(table)
    assets = {path: sha(path) for path in (*result.glob('*.json'), table, result / 'findings.md', LOCK,
              HERE / 'fresh_runtime_amendment.json', HERE / 'fresh_reset_recovery_lock.json',
              HERE / 'fresh_reset_physics_audit.json', HERE / 'fresh_reset_replacement_readback.json',
              HERE / 'fresh_reset_recovery.py',
              HERE / 'fresh_panel_run.py', HERE / 'fresh_panel_report.py')}
    roots = (HERE, HERE / 'fresh_panel_reset_recovery')
    for row in rows:
        for arm in ARMS:
            relative = Path(f"fresh_panel_run_{row[f'{arm}_job']}") / row['case'] / arm / 'verified.json'
            receipt, = (root / relative for root in roots if (root / relative).is_file())
            proof = read(receipt)
            assert proof['arm'] == arm and proof['case'] == row['case'] and proof['plan'] == panel_hash
            assert proof['job'] == row[f'{arm}_job']
            assets[receipt] = sha(receipt)
            assets.update({receipt.with_name(name): digest for name, digest in proof['assets'].items()})
    for path in (HERE / 'fresh_start_probe_7583381/verified.json', HERE / 'fresh_start_probe_7583449/verified.json',
                 HERE / 'fresh_start_probe_7583450/verified.json'):
        assets[path] = sha(path)
    for path in read(HERE / 'fresh_reset_recovery_lock.json')['cases'].values():
        anchor = Path(path['archived_anchor'])
        assets[anchor] = sha(anchor)
        assets.update({anchor.with_name(name): digest for name, digest in read(anchor)['assets'].items()})
    for row in read(HERE / 'fresh_reset_physics_audit.json')['rows']:
        assets[Path(row['error'])] = row['error_sha256']
    bundle = result / 'verified_panel.tar.gz'
    index = {path.relative_to(HERE).as_posix(): digest for path, digest in assets.items()}
    if not bundle.exists():
        with TemporaryDirectory(dir=result) as scratch:
            temp = Path(scratch) / bundle.name
            with temp.open('xb') as raw, gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0) as zipped:
                with tarfile.open(mode='w', fileobj=zipped) as tar:
                    for name, expected in sorted(index.items()):
                        data = (HERE / name).read_bytes()
                        assert hashlib.sha256(data).hexdigest() == expected, name
                        entry = tarfile.TarInfo(name)
                        entry.size = len(data)
                        tar.addfile(entry, io.BytesIO(data))
                    encoded = (json.dumps(index, indent=2) + '\n').encode()
                    entry = tarfile.TarInfo('SHA256.json')
                    entry.size = len(encoded)
                    tar.addfile(entry, io.BytesIO(encoded))
            temp.replace(bundle)
    with tarfile.open(bundle, mode='r|gz') as tar:
        seen = set()
        for entry in tar:
            data = tar.extractfile(entry).read()
            assert entry.name not in seen
            seen.add(entry.name)
            if entry.name == 'SHA256.json':
                assert json.loads(data) == index
            else:
                assert hashlib.sha256(data).hexdigest() == index[entry.name], entry.name
    assert seen == set(index) | {'SHA256.json'}
    return bundle


if __name__ == '__main__':
    product = pack(HERE / 'fresh_panel_results')
    # The previous teacher study has finished; retain the separate 512 MB allowance for live writers.
    publish(HERE, {str(product): sha(product)}, 'clean_appearance_router_independent',
            'fresh_shared_receipt.json', reserved_bytes=512_000_000)
