"""Preserve the official expanded comparison and exactly verified trial evidence."""

import gzip
import hashlib
import io
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory

from research_week_20261204.grasp_handoff.archive import publish
from research_week_20261204.scene_retrieval_alignment.full_panel import read, sha
from .expanded_panel import ARMS, COMPARISON, EXECUTION, HERE
from .expanded_panel_report import OUT, collect


def evidence():
    _, coverage, rows = collect()
    result = read(OUT / 'analysis.json')
    assert coverage == result['coverage'] and coverage['scored_arms'] == dict.fromkeys(ARMS, 140)
    assert coverage['complete_pairs'] == len(rows) == 140 and not coverage['missing']
    table = OUT / 'paired_cases.csv'
    assert sha(table) == result['case_table']
    files = {path: sha(path) for path in (COMPARISON, EXECUTION, table, OUT / 'analysis.json', OUT / 'findings.md')}
    for path, expected in read(EXECUTION)['sources'].items():
        source = Path(path)
        # The frozen package references the separate official Plus source file by digest.
        if source.is_relative_to(HERE):
            files[source] = expected
    for row in rows:
        for arm in ARMS:
            receipt = Path(row[f'{arm}_receipt'])
            record = read(receipt)
            files[receipt] = sha(receipt)
            files.update({receipt.with_name(name): value for name, value in record['assets'].items()})
            for file in (receipt.parents[1] / 'qualified_start.json', receipt.parents[2] / 'allocation.json'):
                files[file] = sha(file)
    for path in HERE.glob('expanded_run_*/*/infrastructure_error.json'):
        files[path] = sha(path)
    return {path.relative_to(HERE).as_posix(): digest for path, digest in sorted(files.items())}


def pack(files):
    destination = OUT / 'verified_panel.tar.gz'
    if not destination.exists():
        with TemporaryDirectory(dir=OUT) as scratch:
            temporary = Path(scratch) / destination.name
            with temporary.open('xb') as raw, gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0) as zipped:
                with tarfile.open(mode='w', fileobj=zipped) as tar:
                    for name, expected in files.items():
                        data = (HERE / name).read_bytes()
                        assert hashlib.sha256(data).hexdigest() == expected, name
                        entry = tarfile.TarInfo(name)
                        entry.size = len(data)
                        tar.addfile(entry, io.BytesIO(data))
                    index = (json.dumps(files, indent=2) + '\n').encode()
                    entry = tarfile.TarInfo('SHA256.json')
                    entry.size = len(index)
                    tar.addfile(entry, io.BytesIO(index))
            temporary.replace(destination)
    with tarfile.open(destination, mode='r|gz') as tar:
        seen = set()
        for member in tar:
            blob = tar.extractfile(member).read()
            assert member.name not in seen
            seen.add(member.name)
            if member.name == 'SHA256.json':
                assert json.loads(blob) == files
            else:
                assert hashlib.sha256(blob).hexdigest() == files[member.name], member.name
        assert seen == set(files) | {'SHA256.json'}
    return destination


if __name__ == '__main__':
    product = pack(evidence())
    publish(HERE, {str(product): sha(product)}, 'clean_appearance_router_expanded',
            'expanded_shared_receipt.json', reserved_bytes=512_000_000)
