"""Archive the combined report and numerical evidence for the two new orders."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from research_week_20261204.grasp_handoff.archive import publish
from .paired_routing_analysis import file_digest, read_complete


HERE = Path(__file__).resolve().parent
ARMS = ('native', 'retrieval', 'router')


def read(path):
    return json.loads(path.read_text())


def evidence():
    combined = HERE / 'replicated_official_panel.json'
    report = read(combined)
    paths = (combined, HERE / 'replicated_official_findings.md', HERE / 'replica_evaluation_lock.json')
    files = {path: file_digest(path) for path in paths}
    for order in ('1', '2'):
        root = HERE / 'replica_evaluation' / f'order_{order}'
        directory = root / 'expanded_results'
        rows, sources = read_complete(directory)
        identity = file_digest(root / 'execution.json')
        assert report['sources'][order] == dict(sources, execution=identity) and len(rows) == 140
        paths = (root / 'execution.json', directory / 'analysis.json', directory / 'paired_cases.csv')
        files.update({path: file_digest(path) for path in paths})
        for row in rows:
            for arm in ARMS:
                receipt = Path(row[arm + '_receipt'])
                record = read(receipt)
                assert (record['arm'], record['case'], record['execution']) == (arm, row['case'], identity)
                sources = (receipt, receipt.parents[1] / 'qualified_start.json', receipt.parents[2] / 'allocation.json')
                files.update({path: file_digest(path) for path in sources})
                files.update({receipt.with_name(name): digest for name, digest in record['assets'].items()})
        for failure in root.glob('expanded_run_*/*/infrastructure_error.json'):
            files[failure] = file_digest(failure)
    return {path.relative_to(HERE).as_posix(): digest for path, digest in sorted(files.items())}


def main():
    files = evidence()
    bundle = HERE / 'replicated_official_evidence.zip'
    if not bundle.exists():
        with TemporaryDirectory(dir=HERE) as directory:
            temporary = Path(directory) / bundle.name
            with ZipFile(temporary, 'x', compression=ZIP_DEFLATED, compresslevel=6) as archive:
                for name, digest in files.items():
                    data = (HERE / name).read_bytes()
                    assert sha256(data).hexdigest() == digest
                    archive.writestr(name, data)
                archive.writestr('SHA256.json', json.dumps(files, indent=2) + '\n')
            temporary.replace(bundle)
    with ZipFile(bundle) as archive:
        assert set(archive.namelist()) == set(files) | {'SHA256.json'}
        assert json.loads(archive.read('SHA256.json')) == files
        assert all(sha256(archive.read(name)).hexdigest() == digest for name, digest in files.items())
    publish(HERE, {str(bundle): file_digest(bundle)}, 'clean_appearance_router_replicated', 'replicated_shared_receipt.json',
            reserved_bytes=512_000_000)

if __name__ == '__main__':
    main()
