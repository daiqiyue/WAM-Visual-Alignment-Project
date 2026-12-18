"""Audit the fixed v111 data coverage and grouped-target RAM envelope."""
from collections import Counter
import json
from pathlib import Path

from v33.common import ROOT, now, sha, write

BASE = Path(__file__).resolve().parent
REFERENCE = ROOT / 'alignment/v111_scratch_multilayer_head'
OFFSETS = (2, 4, 6, 8)


def main():
    plan = json.loads((REFERENCE / 'execution_plan.json').read_text())
    split_path = ROOT / 'dataset_split_v3.json'
    episodes = json.loads(split_path.read_text())['episodes']
    train = {ep['episode_index']: ep for ep in episodes if ep['split'] == 'train'}
    validation = [ep for ep in episodes if ep['split'] == 'validation']
    assert len(train) == 308 and len(validation) == 71
    assert train.keys().isdisjoint(ep['episode_index'] for ep in validation)
    output = {}
    for count in (2500, 5000):
        entry = plan['cache_manifests'][str(count)]
        path = Path(entry['path'])
        assert sha(path) == entry['sha256']
        rows = json.loads(path.read_text())['rows']
        assert len(rows) == len({(r['episode_index'], r['frame']) for r in rows}) == count
        seen = set()
        masks, per_task = Counter(), [Counter() for _ in range(10)]
        for row in rows:
            ep = train[row['episode_index']]
            assert row['split'] == ep['split'] == 'train' and 0 <= row['frame'] < ep['length']
            assert row['task_index'] == ep['task_index'] and row['episode_length'] == ep['length']
            seen.add(row['episode_index'])
            valid = sum(row['frame'] + offset < ep['length'] for offset in OFFSETS)
            masks[valid] += 1
            per_task[row['task_index']][valid] += 1
        assert seen == train.keys()
        cases = count + 2 * len(validation)
        feature_bytes = cases * 3 * 784 * 2048 * 2
        target_bytes = cases * 784 * 768 * 2
        output[str(count)] = dict(training_windows=count, training_episodes=len(seen),
            valid_future_count_histogram=dict(sorted(masks.items())),
            full_future_target_windows=masks[4], current_target_only_windows=count - masks[4],
            per_task_valid_future_count=[dict(sorted(x.items())) for x in per_task],
            inputs_BF16_bytes=feature_bytes, grouped_targets_BF16_bytes=target_bytes,
            total_input_and_target_tensor_bytes=feature_bytes + target_bytes,
            mask_tensor_bytes=cases * 784, cases_with_validation=cases, source_sha256=entry['sha256'])
    assert plan['validation_indices'] == list(range(142))
    validation_valid = sum(int((ep['length'] - 1) * fraction) + max(OFFSETS) < ep['length']
                           for ep in validation for fraction in (.25, .75))
    write(BASE / 'window_coverage.json', dict(
        utc=now(), split_sha256=sha(split_path), validation_windows=142,
        validation_windows_with_full_future=validation_valid, candidates=output,
        scope='Existing metadata and tensor-size calculation only. Excludes decoded frames, allocator overhead, and optimizer.'))


if __name__ == '__main__':
    main()
