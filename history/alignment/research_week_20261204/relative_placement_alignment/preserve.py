"""Verify placements, paired outcomes and small shared artifacts."""

from argparse import ArgumentParser
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
import json

from research_week_20261204.camera_geometry_gate.qualify import read, sha, write
from research_week_20261204.grasp_handoff.archive import publish


HERE = Path(__file__).resolve().parent


def preserve_fit(job):
    base = HERE / f'GPU_{job}'
    raw = base / 'verified.json'
    proof = read(raw)
    checkpoint = base / 'models.json'
    frames = base / 'frame_hashes.json'
    assert proof['plus_training_inputs'] == 0 and proof['model_sha256'] == sha(checkpoint)
    assert proof['frame_receipt_sha256'] == sha(frames)
    publish(base, {str(p): sha(p) for p in (raw, checkpoint, frames)},
            f'relative_placement_fit_{job}', 'shared_fit_receipt.json', reserved_bytes=512_000_000)


def preserve_expanded(job):
    base = HERE / 'expanded_fit' / f'GPU_{job}'
    original = base / 'verified.json'
    paired = base / 'same_validation_comparison.json'
    checkpoint = base / 'models.json'
    frames = base / 'frame_hashes.json'
    proof, comparison = read(original), read(paired)
    assert comparison['plus_training_inputs'] == proof['plus_training_inputs'] == 0
    assert comparison['expanded'] == sha(original) and comparison['common_validation_events'] == 57
    assert proof['model_sha256'] == sha(checkpoint) and proof['frame_receipt_sha256'] == sha(frames)
    publish(base, {str(p): sha(p) for p in (original, checkpoint, frames, paired)},
            f'relative_placement_expanded_{job}', 'shared_receipt.json', reserved_bytes=512_000_000)


def preserve_proprio(job):
    base = HERE / f'proprio_GPU_{job}'
    score = base / 'verified.json'
    proof = read(score)
    assert proof['plus_training_inputs'] == 0 and proof['scored_rollouts'] == len(proof['cases']) == 40
    files = {score: sha(score)}
    for item in proof['cases']:
        path = Path(item['arm'])
        assert path.is_relative_to(base) and sha(path) == item['sha256']
        result = read(path)
        assert result['execution'] == proof['lock'] and result['case'] == item['case']
        files[path] = item['sha256']
        for name, expected in result['assets'].items():
            data = path.with_name(name)
            assert sha(data) == expected
            files[data] = expected
    assert sum(name.name == 'actions.npy' for name in files) == 40
    archive = base / 'actions_and_scores.zip'
    manifest = {str(path.relative_to(base)): expected for path, expected in files.items()}
    if not archive.exists():
        with ZipFile(archive, 'x', ZIP_DEFLATED) as bundle:
            for path in files:
                bundle.write(path, path.relative_to(base))
            bundle.writestr('SHA256.json', json.dumps(manifest, indent=2))
    from hashlib import sha256
    with ZipFile(archive) as bundle:
        assert set(bundle.namelist()) == set(manifest) | {'SHA256.json'}
        assert json.loads(bundle.read('SHA256.json')) == manifest
        assert all(sha256(bundle.read(name)).hexdigest() == expected for name,expected in manifest.items())
    publish(base, {str(archive): sha(archive)}, f'relative_placement_proprio_{job}',
            'shared_receipt.json', reserved_bytes=512_000_000)


def report(job):
    from .deploy import ARMS, LOCK, RUNS, SHARDS
    from research_week_20261204.clean_appearance_router import expanded_panel as prior

    plan = read(LOCK)
    cases = {c['case_id']: c for c in plan['cases']}
    decision = read(HERE / f'fit_admission_{job}.json')
    assert decision['fit_job'] == job and decision['plan'] == sha(LOCK) and decision['selected'] in ('current', 'temporal')
    covered = {}
    files = {LOCK, HERE / f'fit_admission_{job}.json'}
    rows = []
    for state in sorted(RUNS.glob('GPU_*/verified.json')):
        doc = read(state)
        if doc['fit_job'] != job:
            continue
        assert doc['lock'] == sha(LOCK) and doc['plus_training_inputs'] == 0
        assert doc['shard'] not in covered
        covered[doc['shard']] = doc['job']
        files.add(state)
        for cid, children in doc['cases'].items():
            case = cases[cid]
            baseline = prior.checked_arm(Path(plan['baseline'][cid]['router']), case, plan['parent'])
            out = dict(case=cid, category=case['category'], task=case['task_index'], original=int(baseline['success']))
            assert set(children) == set(ARMS)
            for arm, source in children.items():
                source = Path(source)
                record = prior.checked_arm(source, case, sha(LOCK))
                assert record['treatment'] == arm and record['baseline'] == baseline['success']
                assert record['first'] == baseline['first'] and record['choice'] == baseline['choice']
                files.add(source)
                files.update(source.with_name(name) for name in record['assets'])
                out[arm] = int(record['success'])
                out[arm + '_first_changed'] = record['first_changed']
            rows.append(out)
    assert set(covered) == set(range(SHARDS))
    assert len(rows) == len({r['case'] for r in rows}) == 40
    summary = {}
    for category in sorted({r['category'] for r in rows}):
        selected = [r for r in rows if r['category'] == category]
        counts = {a: sum(r[a] for r in selected) for a in ('original', *ARMS)}
        paired = {
            a: {d: [r['case'] for r in selected if r['visual'] - r[a] == sign]
                for d, sign in (('gained', 1), ('lost', -1))}
            for a in ('original', 'proprio')
        }
        summary[category] = dict(n=len(selected), counts=counts, visual_vs=paired)
    out = HERE / f'development_{job}'
    out.mkdir()
    verified = out / 'verified.json'
    write(verified, dict(lock=sha(LOCK), new_rollouts=80, plus_training_inputs=0, fit_job=job,
                         jobs=covered, head=decision['selected'], summary=summary, rows=rows))
    files.add(verified)
    manifest = {}
    archive = out / 'evidence.zip'
    with ZipFile(archive, 'x', ZIP_DEFLATED) as bundle:
        for path in sorted(files):
            key = str(path.relative_to(HERE))
            raw = path.read_bytes()
            manifest[key] = sha(path)
            bundle.writestr(key, raw)
        bundle.writestr('SHA256.json', json.dumps(manifest, indent=2))
    publish(out, {str(archive): sha(archive)}, f'relative_placement_development_{job}',
            'shared_receipt.json', reserved_bytes=512_000_000)
    print(summary, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('fit', 'report', 'expanded', 'proprio'))
    parser.add_argument('fit_job', type=int)
    args = parser.parse_args()
    {'fit': preserve_fit, 'report': report, 'expanded': preserve_expanded, 'proprio': preserve_proprio}[args.mode](args.fit_job)
