"""Score the same recoverable step of both clean scene-reference objectives."""

from argparse import ArgumentParser
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch

from v33.common import ROOT, digest, now, sha, write
from v92_checkpoint_io.checkpoint import decompress, stream_sha
from v331_current_spatial_edges import evaluate as endpoint
from v365_camera_isolation.development import NODES
from v381_matched_reader_bands.compare import paired


BASE = Path(__file__).resolve().parent
OUT = BASE / 'development'
REGISTRY = OUT / 'registry.json'
ORIGINAL = BASE.parent / 'v362_native_scene_invariance'
RECOVERY = BASE.parent / 'reports/native_quota_resume_checkpoint_audit_20261122.json'
JOBS = {'cross_scene': '7235743', 'same_scene': '7235748'}
ARMS = tuple(JOBS)
STEP = 10750
UPDATES = 750
OBS = endpoint.RUNNER
SHARED = endpoint.shared
read = endpoint.read


def file_for(arm, name):
    return ORIGINAL / arm / f'GPU_{JOBS[arm]}_full' / name


def checkpoint_identity(receipt, plan):
    import torch

    path = Path(receipt['path'])
    assert sha(path) == receipt['sha256'] and path.stat().st_size == receipt['bytes']
    with path.open('rb') as source:
        raw = decompress(source)
    assert stream_sha(raw) == receipt['uncompressed_sha256'] and raw.getbuffer().nbytes == receipt['uncompressed_bytes']
    data = torch.load(raw, map_location='cpu', weights_only=False)
    assert data['plan_sha256'] == plan['identity_sha256'] and data['sources'] == plan['sources']
    parameters = data['parameters']
    assert len(parameters) == 336 and all(torch.isfinite(value).all() for value in parameters.values())
    identity = hashlib.sha256()
    for name, value in parameters.items():
        identity.update(name.encode())
        identity.update(value.contiguous().view(torch.uint8).numpy().tobytes())
    return data, identity.hexdigest()


def branch_record(arm, design, recovered):
    from v110_key_selected_evaluation.dispatch_ood import observe

    root = ORIGINAL / arm
    plan_path = root / 'plan.json'
    plan = read(plan_path)
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    assert plan['original_clean_only'] and plan['teacher_only_in_loss'] and plan['teacher_in_deployment'] is False
    assert plan['native_784'] and plan['reader_count'] == 8 and plan['no_plus_in_fit_or_selection']
    assert all(sha(ROOT / path) == expected for path, expected in plan['sources'].items())
    assert observe(JOBS[arm]) == ('FAILED', '1:0') and sha(plan_path) == recovered['design_sha256']
    receipt_path = file_for(arm, f'checkpoint_{STEP}_receipt.json')
    receipt = read(receipt_path)
    assert receipt['sha256'] == recovered['sha256'] and receipt['path'] == recovered['file']
    assert recovered['hashes_match'] and recovered['step'] == STEP
    # Check that CPU deserialization uses the same name ordering as the native GPU fingerprint.
    smoke_path = root / 'verified_smoke.json'
    smoke = read(smoke_path)
    _, known = checkpoint_identity(smoke['point']['receipt'], plan)
    assert known == smoke['point']['fingerprint']
    payload, fingerprint = checkpoint_identity(receipt, plan)
    assert payload['step'] == STEP and payload['coverage']['split'] == 'train'
    assert len(payload['optimizer']['state']) == 336
    assert all(int(state['step']) == STEP for state in payload['optimizer']['state'].values())

    log = file_for(arm, 'updates.jsonl')
    assert sha(log) == recovered['update_log_sha256']
    updates = [json.loads(line) for line in log.read_text().splitlines()][:UPDATES]
    assert len(updates) == UPDATES
    auxiliary = []
    for row, spec in zip(updates, plan['schedule'][:UPDATES], strict=True):
        assert spec['window']['split'] == 'train' and row['key'] == spec['key'] and row['step'] == spec['index'] + 1
        ix = design['auxiliary_steps'].get(str(spec['index']))
        region = row['region']
        assert (ix is None) == (region is None)
        if region is not None:
            assert region['pair'] == ix and region['anchor'] == design['training_pairs'][ix][arm]
            assert 0 <= region['applied'] <= .15 * region['ordinary'] + 1e-8
            auxiliary.append(ix)
    validation_path = file_for(arm, f'validation_{STEP}.json')
    validation = read(validation_path)
    assert len(validation) == 142 and len({row['episode'] for row in validation}) == 71
    point = dict(step=STEP, receipt=receipt, fingerprint=fingerprint)
    files = [plan_path, receipt_path, smoke_path, log, validation_path]
    return plan, point, auxiliary, validation, files


def freeze():
    import numpy as np

    manifest, protocol = endpoint.REFERENCE.checked()
    native = read(endpoint.ANCHOR)
    assert native['complete_protocol'] and native['protocol'] == protocol['identity_sha256']
    assert [row['case_id'] for row in native['rows']] == manifest['case_ids'] and len(native['rows']) == 140
    recovery = read(RECOVERY)['checkpoint_audits']
    design = read(ORIGINAL / 'plan.json')
    proof = read(ORIGINAL / 'verified_data_contract.json')
    assert proof['frozen_references_audited'] and proof['training_contracts_paired']
    assert all(sha(ROOT / path) == expected for path, expected in proof['source_sha256'].items())
    records = {arm: branch_record(arm, design, recovery[arm]) for arm in ARMS}
    left, right = records.values()
    left_plan, right_plan = left[0], right[0]
    for field in ('checkpoint', 'schedule', 'validation_indices', 'design', 'offsets', 'current_views'):
        assert left_plan[field] == right_plan[field], field
    assert left[2] == right[2] and len(left[2]) == 187
    validation_ids = [(r['index'], r['key'], r['episode']) for r in left[3]]
    assert validation_ids == [(r['index'], r['key'], r['episode']) for r in right[3]]
    assert all(plan['cases'] == manifest['case_ids'] and plan['protocol'] == protocol['identity_sha256']
               for plan, *_ in records.values())
    episodes = {item['window']['episode_index'] for item in left_plan['schedule'][:UPDATES]}
    assert episodes.isdisjoint({r[2] for r in validation_ids})
    available, fs = endpoint.quota(), os.statvfs(BASE)
    assert min(available['hard_limit_bytes'] - available['used_bytes'], fs.f_bavail * fs.f_frsize) >= len(ARMS) * SHARED.hard.LOCAL_BYTES
    assert min(available['file_limit'] - available['files'], fs.f_favail) >= 3000 * len(ARMS)
    readout = {arm: {metric: float(np.mean([r[metric] for r in validation]))
                     for metric in ('mae', 'first_four')} for arm, (_, _, _, validation, _) in records.items()}
    files = [Path(__file__), RECOVERY, ORIGINAL / 'plan.json', ORIGINAL / 'verified_data_contract.json',
             endpoint.ANCHOR, endpoint.REFERENCE.MANIFEST, endpoint.RENDERER.CONTRACT, *BASE.glob('*.sbatch')]
    files.extend(path for record in records.values() for path in record[-1])
    sources = {str(path): sha(path) for path in files}
    registry = dict(utc=now(), protocol=protocol['identity_sha256'], arms={}, candidate_clean_minimum=0,
                    original_clean_only=True, fitting_updates_this_round=0, partial_training_endpoint=True,
                    exact_paired_updates=UPDATES, auxiliary_updates=len(left[2]), training_episodes=len(episodes),
                    validation_windows=142, validation_episodes=71, existing_clean_validation=readout)
    for arm, (plan, point, _, _, _) in records.items():
        p = dict(utc=now(), arm=arm, cases=manifest['case_ids'], protocol=registry['protocol'], point=point,
                 frozen_training_plan=plan['identity_sha256'], clean_fixture=manifest['fixtures']['clean_t00_i07'],
                 renderer=endpoint.RENDERER.checked(endpoint.RENDERER.CONTRACT)['identity_sha256'],
                 replan_steps=8, plus_not_used_for_fit=True, shared_writes=0, sources=sources)
        p['identity_sha256'] = digest(p)
        target = OUT / arm / 'plan.json'
        assert not target.exists()
        write(target, p)
        registry['arms'][arm] = dict(path=str(target), identity_sha256=p['identity_sha256'])
    registry['identity_sha256'] = digest(registry)
    write(REGISTRY, registry)
    print('PAIRED_SCENE_ENDPOINTS_LOCKED', registry['identity_sha256'], readout, flush=True)


@contextmanager
def evaluator(arm):
    folder = OUT / arm
    with patch.multiple(OBS, BASE=BASE, OUT=folder, PLAN=folder / 'plan.json', ARM=arm, LAST=STEP,
                        ASSET_ROOT=folder / 'private_rollouts', EVAL_BYTES=SHARED.hard.LOCAL_BYTES,
                        fit_plan=lambda: read(ORIGINAL / arm / 'plan.json'), Budget=SHARED.hard.case_budget):
        yield


def summarize(registry):
    native = read(endpoint.ANCHOR)['rows']
    references = {row['case_id']: row for row in native}
    sources = {str(endpoint.ANCHOR): sha(endpoint.ANCHOR)}
    outcomes = {'v184': {row['case_id']: bool(row['candidate']) for row in native}}
    rows = {}
    for arm, info in registry['arms'].items():
        p = read(info['path'])
        rows[arm] = []
        for i in range(7):
            path = OUT / arm / f'verified_shard{i}.json'
            detail = read(path)
            assert detail['eval_plan_sha256'] == p['identity_sha256'] and len(detail['rows']) == 20
            rows[arm].extend(detail['rows'])
            sources[str(path)] = sha(path)
        assert [r['case_id'] for r in rows[arm]] == p['cases']
        for r in rows[arm]:
            assert r['checkpoint_sha256'] == p['point']['receipt']['sha256']
            assert all(r[k] == references[r['case_id']][k] for k in endpoint.IDENTITY)
        outcomes[arm] = {r['case_id']: bool(r['success']) for r in rows[arm]}
    grouping = {r['case_id']: dict(task=r['task_index'], category=r['category']) for r in native}
    metrics = {f'{arm}_versus_{reference}': paired(outcomes[reference], outcomes[arm], grouping)
               for arm, reference in (('cross_scene', 'same_scene'), ('cross_scene', 'v184'), ('same_scene', 'v184'))}
    write(OUT / 'paired.json', dict(utc=now(), registry=registry['identity_sha256'], metrics=metrics,
                                   rows=rows, sources=sources, fixed_exposed_development=True, original_clean_only=True,
                                   new_updates=0, matched_partial_updates=UPDATES, final_holdout_cases=0))
    print('PAIRED_SCENE_ENDPOINTS_SCORED', metrics, flush=True)


def dispatch():
    with patch.multiple(SHARED, BASE=BASE, OUT=OUT, REGISTRY=REGISTRY, ARMS=ARMS,
                        evaluator=evaluator, summarize=summarize, qualified_nodes=lambda _: list(NODES)):
        SHARED.dispatch()


def score(arm, shard):
    with evaluator(arm), patch.object(endpoint.RENDERER, 'score_cases', SHARED.hard.compact_video.score_cases):
        OBS.score(shard)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('freeze')
    sub.add_parser('dispatch')
    run = sub.add_parser('score')
    run.add_argument('arm', choices=ARMS)
    run.add_argument('shard', type=int, choices=range(7))
    args = vars(parser.parse_args())
    {'freeze': freeze, 'dispatch': dispatch, 'score': score}[args.pop('command')](**args)
