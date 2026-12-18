"""Use a measured allocation for the same locked fresh-head OOD evaluation."""
import json
import sys
from unittest.mock import patch

from v33.common import LIMIT_BYTES, sha
from v34 import safe_storage
from v107_action_key_main.common import BASE as MAIN
from v110_key_selected_evaluation.common import ASSETS as SELECTED_ASSETS, BASE as SELECTED
from v111_scratch_multilayer_head.common import storage_snapshot_lock

from .budget import used_bytes
from .common import ASSETS, BASE

MIN_ASSET_LIMIT = 500_000_000
EXTRA_MARGIN = 10_000_000


def envelope(shared_used, current_assets, selected_remaining, original_asset_limit):
    available = LIMIT_BYTES - shared_used - selected_remaining - EXTRA_MARGIN
    limit = min(original_asset_limit, current_assets + available)
    if limit < MIN_ASSET_LIMIT or available < 0:
        raise ValueError(f'Fresh-head OOD capacity insufficient: asset limit {limit:,} B, '
                         f'minimum {MIN_ASSET_LIMIT:,} B, existing assets {current_assets:,} B.')
    anticipated = selected_remaining + max(0, limit - current_assets) + EXTRA_MARGIN
    assert shared_used + anticipated <= LIMIT_BYTES
    return dict(passed=True, cap_bytes=LIMIT_BYTES, used_bytes=shared_used,
                anticipated_bytes=anticipated, own_asset_limit_bytes=limit,
                current_asset_bytes=current_assets, selected_remaining_bytes=selected_remaining,
                extra_margin_bytes=EXTRA_MARGIN)


def source_identity():
    return {name: sha(BASE / name) for name in ('adaptive_ood.py', 'adaptive_ood_GPU.sbatch')}


def capacity(execution, _original_reservation):
    proof = json.loads((MAIN / 'completed.json').read_text())
    assert proof['status'] == 'completed_all3_action_key20000_GPU_CPU_verified'
    selected = json.loads((SELECTED / 'execution_plan.json').read_text())
    measurements = json.loads((BASE / 'historical_case_bytes.json').read_text())['measurements']
    case_bytes = {}
    for row in measurements:
        if row['case_id'].startswith('plus_'):
            case_bytes[row['case_id']] = max(case_bytes.get(row['case_id'], 0), row['bytes'])
    assert len(case_bytes) == 120
    per_case = execution['per_case_reservation_bytes']
    assert max(case_bytes.values()) * 2 < per_case
    safe_storage.BASE = BASE
    with storage_snapshot_lock():
        selected_remaining = max(0, selected['new_evaluation_plus_logs_reservation_bytes']
                                 - used_bytes(SELECTED_ASSETS))
        current_assets = used_bytes(ASSETS)
        shared_used = safe_storage.measure_usage()
        estimated_execution_floor = current_assets + sum(case_bytes.values()) + per_case + 20_000_000
        result = envelope(shared_used, current_assets, selected_remaining,
                          execution['own_asset_limit_bytes'])
        assert result['own_asset_limit_bytes'] >= estimated_execution_floor, (
            'Admission below historical comparable storage plus one active trial and preflight allowance',
            result['own_asset_limit_bytes'], estimated_execution_floor)
    return dict(**result, implementation='adaptive fresh-head OOD reservation',
                main_completed_sha256=sha(MAIN / 'completed.json'),
                historical_OOD_case_max_sum=sum(case_bytes.values()),
                historical_execution_floor_bytes=estimated_execution_floor,
                adaptive_sources=source_identity())


def admit():
    from . import admit_ood

    with patch.object(admit_ood, 'capacity', capacity):
        admit_ood.main()


def apply_budget_limit(build_budget, limit, args, kwargs):
    assert kwargs == dict(limit=600_000_000, per_case=64_000_000, max_active=1)
    assert MIN_ASSET_LIMIT <= limit <= kwargs['limit']
    assert used_bytes(ASSETS) + kwargs['per_case'] <= limit
    return build_budget(*args, **dict(kwargs, limit=limit))


def evaluate():
    from . import evaluate as original

    admission = json.loads((BASE / 'OOD_admission.json').read_text())
    assert admission['passed'] and admission['adaptive_sources'] == source_identity()
    assert admission['used_bytes'] + admission['anticipated_bytes'] <= LIMIT_BYTES
    limit = admission['own_asset_limit_bytes']
    build_budget = original.Budget

    def budget(*args, **kwargs):
        return apply_budget_limit(build_budget, limit, args, kwargs)

    with patch.object(original, 'Budget', budget):
        original.main()


if __name__ == '__main__':
    mode = sys.argv.pop(1)
    if mode == 'admit':
        admit()
    elif mode == 'evaluate':
        evaluate()
    else:
        raise SystemExit(f'Unknown mode {mode!r}')
