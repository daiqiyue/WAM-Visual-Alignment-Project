"""Inspect only OOD cases with verified outcomes from both paired arms."""
import hashlib
import json

from v33.common import now, sha, write
from v94_parallel_predictive_evaluation.result_audit.audit import paired
from v111_scratch_multilayer_head.common import plan as reference_plan

from .deployment import pinned_model
from .evaluate_pair import EVAL, case_slice
from .evaluation_manifest import ARMS, FAMILY, checked_evaluation
from .summary_pair import audit_case, read
from .train_pair import configuration


def collect():
    manifest, protocol = checked_evaluation()
    config = configuration(reference_plan())
    admission = read(EVAL / 'OOD_admission.json')
    assert admission['manifest_sha256'] == manifest['identity_sha256']
    models = {arm: dict(arm=arm, step=5000, sha256=pinned_model(arm, config)[0]['sha256']) for arm in ARMS}
    matched = []
    progress, sources = {}, {}
    for shard in range(1, 7):
        states = {}
        expected = {c['case_id']: c for c in case_slice(manifest, protocol, shard)}
        for arm in ARMS:
            p = EVAL / arm / f'shard{shard}/status.json'
            if not p.exists():
                continue
            snapshot = p.read_bytes()
            s = json.loads(snapshot)
            assert s['manifest_sha256'] == manifest['identity_sha256'] and s['family'] == FAMILY
            assert s['arm'] == arm and s['shard'] == shard
            rows = {r['case_id']: r for r in s['results']}
            assert len(rows) == len(s['results']) and rows.keys() <= expected.keys()
            progress[f'{arm}_{shard}'] = dict(status=s['status'], recorded_trials=len(rows), GPU_job=s['GPU_job'])
            if rows:
                assert s['inference_contract']['checkpoint_sha256'] == models[arm]['sha256']
                assert s['renderer_probe']['all_four_exact'] and s['inference_contract']['teacher_absent']
                states[arm] = (s['GPU_job'], rows)
                sources[str(p)] = hashlib.sha256(snapshot).hexdigest()
        if set(states) != set(ARMS):
            continue
        common = set.intersection(*(set(states[a][1]) for a in ARMS))
        for key in sorted(common):
            for arm in ARMS:
                job, rows = states[arm]
                matched.append(audit_case(expected[key], models[arm], manifest, protocol, rows[key], job))
    case_count = len(matched)//2
    assert len(matched) == 2*len({r['case_id'] for r in matched})
    counts = []
    for label in ('OOD', 'Light Conditions', 'Background Textures', 'Sensor Noise'):
        part = matched if label == 'OOD' else [r for r in matched if r['category'] == label]
        if part:
            comparison = paired(part, *ARMS)
            counts.append(dict(category=label, **comparison,
                successes={arm:sum(r['success'] for r in part if r['arm']==arm) for arm in ARMS}))
    return dict(utc=now(), status='verified_complete_pairs_observed_so_far', fixed_cases_per_arm=120,
                matched_cases_per_arm=case_count, clean_independent_sha256=sha(EVAL/'clean_results/summary.json'),
                manifest_sha256=manifest['identity_sha256'], rates=counts, scheduler_progress=progress,
                source_hashes=sources, evaluated_pairs=matched, scope='Exposed development in assigned shard order; only completed pairs.')


if __name__ == '__main__':
    found = collect()
    write(EVAL / 'matched_ood_progress.json', found)
    print(found['matched_cases_per_arm'], found['rates'], flush=True)
