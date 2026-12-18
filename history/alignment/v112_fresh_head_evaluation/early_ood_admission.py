"""Admit the locked OOD evaluation while unrelated model fits are still live."""
import json
import os
from pathlib import Path
from unittest.mock import patch

from v33.common import sha
from v34 import safe_storage
from v107_action_key_main.common import ASSETS as MAIN_ASSETS, BASE as MAIN
from v110_key_selected_evaluation.common import ASSETS as SELECTED_ASSETS, BASE as SELECTED
from v111_scratch_multilayer_head.common import storage_snapshot_lock

from . import admit_ood
from .budget import used_bytes
from .common import ASSETS, BASE

MARGIN_BYTES = 100_000_000


def remaining_before_main_verification(main_limit, main_used, selected_limit, selected_used):
    # The main limit already includes v110; preserve at least the latter's full
    # remaining allocation even if the main folder grows beyond the estimate.
    return max(main_limit - main_used - selected_used, selected_limit - selected_used, 0)


def capacity(execution, reservation):
    cleanup_id = os.environ['VERIFIED_DUPLICATE_JOB']
    assert cleanup_id.isascii() and cleanup_id.isdigit()
    cleanup = BASE.parent / 'storage_duplicate_inventory_20261119' / f'v38_10000_alias_job_{cleanup_id}.json'
    proof = json.loads(cleanup.read_text())
    assert proof['status'] == 'completed_duplicate_link_restored_and_capacity_measured'
    assert proof['original_paths_preserved'] and not proof['distinct_checkpoint_deleted']
    assert proof['eliminated_duplicate_allocated_bytes'] >= 2_000_000_000
    model, selected = MAIN / 'plan.json', SELECTED / 'execution_plan.json'
    main_limit = json.loads(model.read_text())['all_new_reservation_bytes']
    selected_limit = json.loads(selected.read_text())['new_evaluation_plus_logs_reservation_bytes']
    assert main_limit > selected_limit
    safe_storage.BASE = BASE
    with storage_snapshot_lock():
        main_used, selected_used = used_bytes(MAIN_ASSETS), used_bytes(SELECTED_ASSETS)
        main_complete = (MAIN / 'completed.json').is_file()
        other = (max(0, selected_limit - selected_used) if main_complete else
                 remaining_before_main_verification(main_limit, main_used, selected_limit, selected_used))
        own = max(reservation, execution['full_reservation_bytes'] - used_bytes(ASSETS))
        result = safe_storage.storage_check(other + own + MARGIN_BYTES)
    return dict(**result, admission='early_capacity_only_same_model_cases_and_evaluator',
                remaining_main_and_other_eval_bytes=other, own_remaining_bytes=own, margin_bytes=MARGIN_BYTES,
                full_other_reservations_preserved=True, main_complete_at_admission=main_complete,
                verified_cleanup_sha256=sha(cleanup), early_capacity_source_sha256=sha(Path(__file__)))


if __name__ == '__main__':
    with patch.object(admit_ood, 'capacity', capacity):
        admit_ood.main()
