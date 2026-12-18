"""Real case/hash contract, inherited artifact checks, reset and lease integration."""
import json,os,csv,tempfile
from pathlib import Path
from types import SimpleNamespace
from collections import Counter
import numpy as np
from v33.common import ROOT,write,sha
from v94_parallel_predictive_evaluation.result_audit.audit import check_trial as legacy_check
from .common import BASE,TRAIN,checked_plan
from .budget import Budget,used_bytes
from .policy import Policy
from .inference import pinned_model
from .audit import check_trial


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES');execution,protocol=checked_plan()
    cases=protocol['cases'];assert len(cases)==len({c['case_id'] for c in cases})==140
    assert Counter((c['suite'],c['category']) for c in cases)=={('clean','Clean'):20,('plus','Light Conditions'):40,('plus','Background Textures'):40,('plus','Sensor Noise'):40}
    assert Counter(c['task_index'] for c in cases)=={t:14 for t in range(10)}
    assert all(c['suite']=='clean' for c in cases[:20]) and all(c['variant_previously_exposed'] for c in cases)
    assert execution['selected_step']==5000 and execution['automatic_OOD_submission'] is False
    old=json.loads((ROOT/'alignment/v93_parallel_predictive_main/evaluation_protocol.json').read_text())
    assert cases==old['cases'],'Only execution/model changes, not case selection'
    for c in cases:
        assert c['spec']['policy_seed']==7 and c['spec']['init_state_id'] in [7,8]
        # The reused original guard points to this existing canonical file.
        legacy=ROOT/'alignment/v34/assets/canonical_starts'/(c['case_id']+'.json')
        from v34.common import ASSETS as OLD_ASSETS
        legacy=OLD_ASSETS/'canonical_starts'/(c['case_id']+'.json')
        assert sha(legacy)==c['canonical_reference_sha256']
    checks=['actual140canonical_case_hashes_and_original_guard_paths_match','cases_match_prelocked140_exactly']
    rt=SimpleNamespace(mode='CPU_fixture',reference_cache={'stale':'entry'})
    policy=Policy(rt,'none');policy.calls=13
    a=policy.reset();draw=np.random.standard_normal(4)
    rt.reference_cache['second']='stale';policy.calls=9;b=policy.reset()
    assert np.array_equal(draw,np.random.standard_normal(4)) and policy.calls==0 and not rt.reference_cache
    assert a['entries_cleared']==b['entries_cleared']==1
    checks.append('actual_inherited_counter_cache_numpy_RNG_reset_checked_no_policy_forward')
    with tempfile.TemporaryDirectory(prefix='v100_lease_') as temp:
        folder=Path(temp);assets=folder/'assets';assets.mkdir();external=folder/'external';external.write_bytes(bytes(1000000));(assets/'link').symlink_to(external)
        assert used_bytes(assets)<100000
        budget=Budget(folder/'budget',assets,limit=1000000,per_case=100000,max_active=1)
        with budget.trial('one'):
            try:budget.acquire('second')
            except AssertionError:pass
            else:raise AssertionError('Concurrent writer accepted')
        try:
            with budget.trial('failure'):raise RuntimeError('Fixture writer interruption')
        except RuntimeError:pass
        state=json.loads((budget.base/'budget.json').read_text());assert state['active']['failure']['unresolved_exception']
        checks.append('repaired_scanner_integrated_with_lease_cap_and_failed_reservation_retention')
    previous=ROOT/'alignment/v94_parallel_predictive_evaluation'
    metadata=list(csv.DictReader((previous/'full_results/rollouts.csv').open()))
    fixtures=[next(r for r in metadata if r['arm']=='none' and r['suite']=='clean' and int(r['success'])==success) for success in [0,1]]
    oldprotocol=json.loads((ROOT/'alignment/v93_parallel_predictive_main/evaluation_protocol.json').read_text())
    for row in fixtures:
        case=next(c for c in oldprotocol['cases'] if c['case_id']==row['case_id']);model=dict(arm='none',sha256=row['checkpoint_sha256']);dest=Path(row['metadata']).parent
        validated=legacy_check(dest,case,model,oldprotocol['identity_sha256'],True);assert validated['success']==int(row['success'])
        try:check_trial(dest,case,model,oldprotocol['identity_sha256'])
        except (KeyError,AssertionError):pass
        else:raise AssertionError('Historical artifact relabeled as v100')
    checks.append('real_success_and520failure_audited_old_results_refused_as_v100')
    if not (TRAIN/'completed.json').exists():
        try:pinned_model('none')
        except FileNotFoundError:checks.append('actual_uncompleted_training_gate_refuses_deployment')
        else:raise AssertionError('Incomplete training accepted')
    else:
        _,m=pinned_model('none');assert m['step']==5000 and m['receipt']['exact_training_resume_available']
        checks.append('actual_completed5000_source_pinned')
    out=dict(status='completed_native_relation_evaluation_CPU_checks',CPU_job=os.environ.get('SLURM_JOB_ID'),execution_plan_sha256=execution['identity_sha256'],
        checks=checks,new_training_updates=0,new_rollouts=0,actual_GPU_checkpoint_restore='not run',renderer='not run',IPC='not run',
        scope='CPU real protocol/inherited artifact/reset/lease checks only; not unrun model or control validation')
    assert not (BASE/'CPU_completed.json').exists();write(BASE/'CPU_completed.json',out);print(json.dumps(out),flush=True)


if __name__=='__main__':main()
