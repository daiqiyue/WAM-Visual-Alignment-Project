"""Same clean science, smaller measured clean-only asset envelope."""
import json
from pathlib import Path
from v33.common import ROOT,sha,digest
from ..common import checked_plan

BASE=Path(__file__).parent
MIN_ASSETS=85000000
MAX_ASSETS=90000000
SAFETY=5000000
PER_CASE=16000000


def envelope(used,main_used,main_total):
    remaining=max(0,main_total-main_used)
    available=400000000000-used-remaining-SAFETY
    limit=min(MAX_ASSETS,available)
    assert limit>=MIN_ASSETS,dict(used=used,remaining_main_and_v110=remaining,available=available,minimum=MIN_ASSETS)
    anticipated=remaining+limit+SAFETY
    assert used+anticipated<=400000000000
    return dict(used_bytes=used,anticipated_bytes=anticipated,cap_bytes=400000000000,passed=True,
        remaining_original_main_and_v110_reservation_bytes=remaining,own_asset_limit_bytes=limit,
        safety_bytes=SAFETY,per_case_reservation_bytes=PER_CASE,max_active_trials=1)


def budget_factory(original,args,kwargs,limit):
    assert kwargs==dict(limit=200000000,per_case=64000000,max_active=1)
    assert MIN_ASSETS<=limit<=MAX_ASSETS
    return original(*args,limit=limit,per_case=PER_CASE,max_active=1)


def checked():
    original,_=checked_plan()
    manifest=json.loads((BASE/'execution_plan.json').read_text())
    assert manifest['identity_sha256']==digest({k:v for k,v in manifest.items() if k!='identity_sha256'})
    assert manifest['science_plan_sha256']==original['identity_sha256']
    for name,expected in manifest['sources'].items():assert sha(ROOT/name)==expected,name
    proof=json.loads((BASE/'CPU_completed.json').read_text())
    assert proof['status']=='completed_early_clean_resource_CPU_contracts' and proof['tests']==4
    assert proof['failures']==proof['errors']==0 and proof['amendment_sha256']==manifest['identity_sha256']
    return manifest
