"""Aggregate independently verified clean/Plus shards without filling missing cases."""

from collections import Counter
import hashlib
import json
from pathlib import Path


BASE = Path(__file__).resolve().parent
BRANCHES = {
    'adapter_interpolation': ('v121_adapter_interpolation/evaluation', 'interpolated'),
    'video_weight_merge': ('v122_effective_video_merge/evaluation', 'effective_video_rank8'),
    'future_noise_consensus': ('v124_future_noise_medoid/development', 'future_noise_medoid'),
}


def compare(rows):
    outcomes = [(a['success'], b['success']) for a, b in rows]
    return dict(pairs=len(rows), reference_successes=sum(a for a, _ in outcomes),
                candidate_successes=sum(b for _, b in outcomes), gains=[b['case_id'] for a, b in rows if b['success'] > a['success']],
                losses=[b['case_id'] for a, b in rows if b['success'] < a['success']])


def collect(folder, arm):
    pairs, files = {}, {}
    for source in sorted((BASE.parent / folder).glob('verified_shard*.json')):
        raw = source.read_bytes()
        shard = json.loads(raw)
        assert len(shard['rows']) == 40
        assert Counter(row['arm'] for row in shard['rows']) == {arm: 20, 'none': 20}
        paired = {group: {r['case_id']: r for r in shard['rows'] if r['arm'] == group} for group in ('none', arm)}
        assert len(paired['none']) == 20 and paired['none'].keys() == paired[arm].keys()
        for case, ref in paired['none'].items():
            cur = paired[arm][case]
            assert case not in pairs
            for field in ('suite', 'category', 'task_index', 'init_state_id', 'policy_seed', 'perturbation'):
                assert ref[field] == cur[field], (case, field)
            assert ref['success'] in (0, 1) and cur['success'] in (0, 1)
            pairs[case] = (ref, cur)
        files[str(source.relative_to(BASE.parent))] = dict(job=shard['job'], sha256=hashlib.sha256(raw).hexdigest())
    ordered = [pairs[case] for case in sorted(pairs)]
    clean = [rows for rows in ordered if rows[0]['suite'] == 'clean']
    plus = [rows for rows in ordered if rows[0]['suite'] == 'plus']
    by_category = {category: compare([rows for rows in plus if rows[0]['category'] == category])
                   for category in ('Light Conditions', 'Background Textures', 'Sensor Noise')}
    return dict(source_files=files, clean=compare(clean), plus=compare(plus), by_category=by_category,
                evaluated_plus_tasks=sorted({rows[0]['task_index'] for rows in plus}),
                all_120_plus_verified=len(plus) == 120)


def main():
    data = {name: collect(*source) for name, source in BRANCHES.items()}
    raw = json.dumps(dict(scope='single-seed, exposed development; completed verified shards only', results=data), indent=2) + '\n'
    (BASE / 'verified_plus_progress_20261120.json').write_text(raw)
    for name, row in data.items():
        print(name, row['clean'], row['plus'], row['by_category'])


if __name__ == '__main__':
    main()
