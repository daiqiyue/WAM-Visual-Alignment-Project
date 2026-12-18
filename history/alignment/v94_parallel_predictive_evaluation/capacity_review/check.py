"""Fresh whole-Team capacity check while the prelocked evaluation writes assets."""
import json
import os
from pathlib import Path
from v33.common import ROOT, SHARED, write, sha, now
from v34 import safe_storage
from v94_parallel_predictive_evaluation.atomic_scan_recovery.scan import used_bytes

BASE=Path(__file__).resolve().parent


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    assets=SHARED/'assets/cosmos_visual_alignment/v94_parallel_predictive_evaluation'
    spent=used_bytes(assets)
    remaining=2_100_000_000-spent
    assert remaining>=0
    safe_storage.BASE=BASE
    capacity=safe_storage.storage_check(remaining+50_000_000)
    write(BASE/'completed.json',dict(status='completed_fresh_whole_team_capacity_review',utc=now(),
        CPU_job=os.environ['SLURM_JOB_ID'],source_sha256=sha(__file__),
        own_assets_used_bytes=spent,own_assets_total_budget_bytes=2_100_000_000,
        remaining_reserved_bytes=remaining,additional_logs_reservation_bytes=50_000_000,
        capacity=capacity,new_training_updates=0,assets_deleted=0,
        note='Remaining full original2.1GB asset allocation retained; no reduction based on observed successes.'))
    print(json.dumps(capacity),flush=True)


if __name__=='__main__':main()
