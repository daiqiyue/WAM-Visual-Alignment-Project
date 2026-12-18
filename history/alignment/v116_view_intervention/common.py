"""Pin same-state observations before computing any hybrid policy outputs."""
from collections import Counter
import csv
import json
import os
from pathlib import Path

from v33.common import ROOT, digest, now, sha, write
from v100_native_relation_evaluation.common import BASE as INCUMBENT, checked_plan as native_plan

BASE = Path(__file__).resolve().parent
LOCK = BASE / 'plan.json'
CATEGORIES = ('Background Textures', 'Light Conditions', 'Sensor Noise')
CONDITIONS = ('clean', 'ood', 'restore_external', 'restore_wrist')


def read(path):
    return json.loads(Path(path).read_text())


def prepare():
    from v100_native_relation_evaluation.audit import check_trial
    from v100_native_relation_evaluation.inference import pinned_model

    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and not LOCK.exists()
    _, protocol = native_plan()
    complete = read(INCUMBENT / 'full_completed.json')
    assert sha(complete['summary']) == complete['sha256']
    assert read(complete['summary'])['valid_rollouts'] == 420
    _, model = pinned_model('none')
    data = INCUMBENT / 'full_results/rollouts.csv'
    with data.open(newline='') as stream:
        finished = {r['case_id']: r for r in csv.DictReader(stream) if r['arm'] == 'none'}
    assert len(finished) == 140
    case_index = {r['case_id']: r for r in protocol['cases']}
    records = {}
    for key, case in case_index.items():
        meta = finished[key]
        root = Path(meta['metadata']).parent
        audited = check_trial(root, case, model, protocol['identity_sha256'])
        assert audited['metadata_sha256'] == meta['metadata_sha256']
        assert audited['success'] == int(meta['success'])
        obs = root / 'first_current_before_guard.npz'
        trace = root / 'action_trace.jsonl'
        with trace.open() as stream:
            first = json.loads(stream.readline())
        assert first['video_seed'] == 7 and first['action_seed'] == 8 and first['shape'] == [8, 7]
        records[key] = dict(obs=str(obs), obs_sha256=sha(obs), first_action_sha256=first['action_sha256'],
                   canonical=read(case['canonical_start_reference']), policy_success=audited['success'])
    pairs = []
    for case in protocol['cases']:
        if case['suite'] != 'plus':
            continue
        key = case['case_id']
        clean = f"clean_t{case['task_index']:02d}_i{case['spec']['init_state_id']:02d}"
        first, second = records[clean]['canonical'], records[key]['canonical']
        fields = ('instruction', 'proprio_sha256', 'post_warmup_simulator_state_sha256')
        differences = [name for name in fields if first[name] != second[name]]
        pairs.append(dict(case_id=key, clean_case_id=clean, category=case['category'], task_index=case['task_index'],
                          exact_physical_pair=not differences, unmatched_fields=differences))
    assert Counter(row['category'] for row in pairs) == {c: 40 for c in CATEGORIES}
    assert sum(r['category'] == CATEGORIES[0] and r['exact_physical_pair'] for r in pairs) == 40
    sources = [BASE / f for f in ('common.py', 'probe.py', 'audit.py', 'CPU.sbatch', 'GPU.sbatch')]
    sources.append(INCUMBENT / 'inference.py')
    plan = dict(utc=now(), source_summary_sha256=complete['sha256'], source_csv_sha256=sha(data),
                sources={str(p.relative_to(ROOT)): sha(p) for p in sources}, checkpoint_sha256=model['sha256'],
                model='v100 native no-alignment 5000', source_protocol_sha256=protocol['identity_sha256'],
                cases=records, pairs=pairs, conditions=CONDITIONS, case_policy='All old 120 visual dev pairs; match declared physical and observation fields only',
                seed=7, no_training=True, no_new_rollouts=True)
    plan['identity_sha256'] = digest(plan)
    write(LOCK, plan)
    checked()
    print('Exact pairs', Counter((r['category'], r['exact_physical_pair']) for r in pairs), flush=True)


def checked():
    p = read(LOCK)
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    assert all(sha(ROOT / f) == h for f, h in p['sources'].items())
    assert p['no_training'] and p['no_new_rollouts']
    return p


if __name__ == '__main__':
    prepare()
