"""Check completed shard receipts and report physical readiness per category."""
from collections import Counter
import json
import os

from v33.common import now, sha, write

from .heldout_candidates import OUTPUT
from .inventory import OUT


def key(row):
    return row['category'], row['task_index'], row.get('official_id'), row['init_state_id']


def main():
    manifest = json.loads(OUTPUT.read_text())
    expected = {key(row) for row in manifest['clean'] + manifest['ood']}
    install = OUT / 'heldout_assets_install_CPU_7186331.json'
    rows, sources, shards = [], {}, set()
    for path in sorted(OUT.glob('heldout_all_physics_[0-9]*.json')):
        result = json.loads(path.read_text())
        assert result['status'] == 'checked_full_physical_shard' and len(result['cases']) == 40
        assert result['asset_install_sha256'] == sha(install) and result['manifest_sha256'] == sha(OUTPUT)
        assert result['shard'] not in shards and result['policy_rollouts'] == 0 and result['rendered_RGB'] == 0
        shards.add(result['shard'])
        rows.extend(result['cases'])
        sources[str(path)] = sha(path)
    assert shards == set(range(4)) and len(rows) == len(set(map(key, rows))) == len(expected) == 160
    assert set(map(key, rows)) == expected
    observed = Counter((row['category'], row['repeated_reset_exact']) for row in rows)
    failures = [row for row in rows if not row['repeated_reset_exact']]
    counts = {category: dict(passed=observed[category, True], total=20) for category in sorted({key[0] for key in expected})}
    write(OUT / 'heldout_full_physics_summary.json', dict(utc=now(), CPU_job=os.environ['SLURM_JOB_ID'],
        status='all_locked_physics_passed' if not failures else 'physical_failures_remaining',
        physical_resets_verified=len(rows)-len(failures), counts=counts, failures=failures, sources=sources,
        manifest_sha256=sha(OUTPUT), rendered_rgb_readiness='not established in CPU shards',
        model_or_policy_loaded=False, new_rollouts=0))
    print(counts, flush=True)


if __name__ == '__main__':
    main()
