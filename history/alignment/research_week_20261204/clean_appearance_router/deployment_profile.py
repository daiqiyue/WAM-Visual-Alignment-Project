"""Read deployment costs from the completed fresh and official rollout panels."""

from collections import Counter
import json
from pathlib import Path

import numpy as np

from .paired_routing_analysis import file_digest, read_complete


HERE = Path(__file__).resolve().parent
ARMS = ('native', 'retrieval', 'router')


def distribution(values):
    values = np.asarray(values, dtype=float)
    assert len(values) and np.isfinite(values).all()
    median, p90, p99 = np.quantile(values, [.5, .9, .99])
    return dict(n=len(values), median=float(median), p90=float(p90), p99=float(p99), maximum=float(values.max()))


def chunk_costs(rows):
    assert len(rows) == 210
    memory = 'peak_policy_process_allocated_bytes'
    split = {}
    for actor in ('native', 'retrieval'):
        paired = [row for row in rows if row['choice'] == actor]
        assert all(row['router_job'] == row[actor + '_job'] and row['router_steps'] == row[actor + '_steps']
                   and row['router_end'] == row[actor + '_end'] and row['success'] == row[actor] for row in paired)
        split[actor] = {}
        for metric in ('first_chunk_ms', 'median_chunk_ms'):
            route = [float(row['router_' + metric]) for row in paired]
            control = [float(row[actor + '_' + metric]) for row in paired]
            split[actor][metric] = dict(router=distribution(route), matched_actor=distribution(control),
                                        paired_delta=distribution(np.asarray(route) - control))
    return dict(
        same_job_selected_actor_pairs=split,
        first_chunk_ms={arm: distribution([float(row[arm + '_first_chunk_ms']) for row in rows]) for arm in ARMS},
        episode_median_chunk_ms={arm: distribution([float(row[arm + '_median_chunk_ms']) for row in rows]) for arm in ARMS},
        peak_cuda_pytorch_allocated_histogram={arm: dict(Counter(int(row[arm + '_' + memory]) for row in rows)) for arm in ARMS},
        high_peak_rows=[dict(case=row['case'], job=row[arm + '_job'], arm=arm,
                             first_chunk_ms=float(row[arm + '_first_chunk_ms']), peak_bytes=int(row[arm + '_' + memory]))
                        for row in rows for arm in ARMS if int(row[arm + '_' + memory]) >= 20_000_000_000],
    )


def wall_costs(rows):
    assert len(rows) == 140
    for row in rows:
        records = {}
        for arm in ARMS:
            receipt_path = Path(row[arm + '_receipt'])
            receipt = json.loads(receipt_path.read_text())
            meta_path = receipt_path.with_name('metadata.json')
            assert file_digest(meta_path) == receipt['assets']['metadata.json']
            meta = json.loads(meta_path.read_text())
            score = row['success' if arm == 'router' else arm]
            assert meta['case_id'] == row['case'] == receipt['case'] and receipt['arm'] == arm
            assert meta['status'] == 'completed' and meta['reset_and_all_chunk_seeds_verified']
            assert receipt['job'] == row[arm + '_job'] and meta['steps'] == int(row[arm + '_steps'])
            assert meta['success'] == score and meta['termination_reason'] == row[arm + '_reason']
            seconds = float(meta['seconds'])
            assert seconds > 0
            row[arm + '_seconds'] = seconds
            records[arm] = receipt
        actor = row['choice']
        assert records['router']['assets']['actions.npy'] == records[actor]['assets']['actions.npy']
        assert records['router']['assets']['action_trace.jsonl'] == records[actor]['assets']['action_trace.jsonl']
    return {
        label: {arm: distribution([row[arm + '_seconds'] for row in group]) for arm in ARMS}
        for label, group in (
            ('all', rows),
            ('clean', [row for row in rows if row['category'] == 'Clean']),
            ('ood', [row for row in rows if row['category'] != 'Clean']),
        )
    }


def main():
    fresh, fresh_sources = read_complete(HERE / 'fresh_panel_results')
    official, official_sources = read_complete(HERE / 'expanded_results')
    result = dict(
        sources=dict(familiar_variants=fresh_sources, official_subset=official_sources),
        synchronized_policy_action_chunk_timing=chunk_costs(fresh),
        official_simulation_wall_seconds=wall_costs(official),
        new_rollouts=0,
    )
    with (HERE / 'deployment_profile.json').open('x') as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write('\n')


if __name__ == '__main__':
    main()
