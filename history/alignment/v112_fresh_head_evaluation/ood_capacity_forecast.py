"""Measure shared occupancy against the existing OOD and training reservations."""
import json
import os
from pathlib import Path

from v33.common import now, sha, write
from v34 import safe_storage
from v107_action_key_main.common import ASSETS as MAIN_ASSETS, BASE as MAIN
from v110_key_selected_evaluation.common import ASSETS as SELECTED_ASSETS, BASE as SELECTED
from v111_scratch_multilayer_head.common import storage_snapshot_lock

from .budget import used_bytes
from .common import ASSETS, BASE


def read_json(path):
    return json.loads(path.read_text())


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    assert os.environ.get('SLURM_JOB_ID')
    main_plan = MAIN / 'plan.json'
    selected_plan = SELECTED / 'execution_plan.json'
    head_plan = BASE / 'execution_plan.json'
    main_limit = read_json(main_plan)['all_new_reservation_bytes']
    selected_limit = read_json(selected_plan)['new_evaluation_plus_logs_reservation_bytes']
    head_limit = read_json(head_plan)['full_reservation_bytes']
    shared_limit = read_json(BASE / 'capacity_admission.json')['cap_bytes']

    safe_storage.BASE = BASE
    with storage_snapshot_lock():
        main_used = used_bytes(MAIN_ASSETS)
        selected_used = used_bytes(SELECTED_ASSETS)
        head_used = used_bytes(ASSETS)
        shared_used = safe_storage.measure_usage()

    main_with_selected_remaining = max(0, main_limit - main_used)
    selected_remaining = max(0, selected_limit - selected_used)
    head_remaining = max(0, head_limit - head_used)
    record = {
        'utc': now(),
        'CPU_job': os.environ['SLURM_JOB_ID'],
        'shared_cap_bytes': shared_limit,
        'shared_used_bytes': shared_used,
        'main_used_bytes': main_used,
        'selected_evaluation_used_bytes': selected_used,
        'fresh_head_evaluation_used_bytes': head_used,
        'main_and_selected_reservation_remaining_bytes': main_with_selected_remaining,
        'selected_reservation_remaining_bytes': selected_remaining,
        'fresh_head_OOD_reservation_remaining_bytes': head_remaining,
        'headroom_with_both_existing_reservations_bytes': (
            shared_limit - shared_used - main_with_selected_remaining - head_remaining
        ),
        'headroom_using_post_main_formula_at_current_occupancy_bytes': (
            shared_limit - shared_used - selected_remaining - head_remaining
        ),
        'scope': 'Read-only forecast. Existing main verification and actual OOD admission remain required. The post-main formula does not predict future occupancy.',
        'source_sha256': {str(path): sha(path) for path in [main_plan, selected_plan, head_plan, Path(__file__)]},
    }
    write(BASE / f"capacity_forecast_CPU_{record['CPU_job']}.json", record)
    print(json.dumps(record, indent=2), flush=True)


if __name__ == '__main__':
    main()
