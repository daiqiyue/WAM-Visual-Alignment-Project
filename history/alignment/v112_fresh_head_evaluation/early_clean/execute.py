"""Only scheduling, asset leases and provenance change; no policy operations."""
import json,sys
from v33.common import write,sha,now
from v34 import safe_storage
from v107_action_key_main.common import ASSETS as MAIN_ASSETS,plan as main_plan
from v111_scratch_multilayer_head.common import storage_snapshot_lock
from ..common import BASE as EVALUATION,FAMILY
from ..budget import used_bytes
from .common import BASE,checked,envelope,budget_factory


def admit(manifest):
    from .. import admit as original
    old_capacity=original.capacity

    def capacity(execution,unused_original_phase_reservation):
        assert execution['identity_sha256']==manifest['science_plan_sha256']
        assert unused_original_phase_reservation==220000000
        p=main_plan();safe_storage.BASE=BASE
        with storage_snapshot_lock():
            used_main=used_bytes(MAIN_ASSETS)
            actual=safe_storage.measure_usage()
            result=envelope(actual,used_main,p['all_new_reservation_bytes'])
            result.update(utc=now(),implementation='Full shared scan plus original main-writer envelope, cooperative lock',
                early_clean_amendment=dict(path=str(BASE/'execution_plan.json'),sha256=sha(BASE/'execution_plan.json'),
                    identity_sha256=manifest['identity_sha256'],CPU_proof_sha256=sha(BASE/'CPU_completed.json')))
            with (BASE/'storage_usage.jsonl').open('a') as stream:stream.write(json.dumps(result)+'\n')
            return result

    original.capacity=capacity
    try:original.main()
    finally:original.capacity=old_capacity


def evaluate(manifest):
    from .. import evaluate as original
    assert '--shard' in sys.argv and sys.argv[sys.argv.index('--shard')+1]=='0','Clean only'
    admission=json.loads((EVALUATION/'capacity_admission.json').read_text())
    assert admission['early_clean_amendment']['identity_sha256']==manifest['identity_sha256']
    assert admission['early_clean_amendment']['sha256']==sha(BASE/'execution_plan.json')
    assert admission['execution_plan_sha256']==manifest['science_plan_sha256'] and admission['passed']
    old_budget,old_write=original.Budget,original.write
    limit=admission['own_asset_limit_bytes']

    def budget(*args,**kwargs):return budget_factory(old_budget,args,kwargs,limit)

    def recorded(path,value):
        if isinstance(value,dict) and (value.get('family')==FAMILY or value.get('evaluation_family')==FAMILY):
            value=dict(value,early_clean_execution=admission['early_clean_amendment'])
        return old_write(path,value)

    original.Budget,original.write=budget,recorded
    try:original.main()
    finally:original.Budget,original.write=old_budget,old_write


def main():
    manifest=checked();operation=sys.argv.pop(1)
    assert operation in ['admit','evaluate']
    if operation=='admit':admit(manifest)
    else:evaluate(manifest)


if __name__=='__main__':main()
