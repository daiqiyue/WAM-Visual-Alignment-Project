"""Lock case identities and evaluation code while main training continues."""
import importlib.util
import json
import os
from pathlib import Path
from v33.common import ROOT,SHARED,sha,write,digest,now
from .common import BASE,TRAIN,FAMILY


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    training=json.loads((TRAIN/'plan.json').read_text())
    old=ROOT/'alignment/v99_native_relation_main/evaluation_protocol.json'
    prior=json.loads(old.read_text())
    assert len(prior['cases'])==140
    protocol=dict(utc=now(),cases=prior['cases'],arms=['none','current','future'],
        checkpoint_selection='Completed20000 cohort, independently select eacharm milestone by full142clean validation actionFM; minimum/tieearlier, no OOD outcomes.',
        source_case_protocol=str(old.relative_to(ROOT)),source_case_protocol_sha256=prior['identity_sha256'],
        source_case_file_sha256=sha(old),scope=prior['scope'],new_rollouts_submitted=False)
    protocol['identity_sha256']=digest(protocol)
    assert not (BASE/'evaluation_protocol.json').exists();write(BASE/'evaluation_protocol.json',protocol)
    preflight=SHARED/'assets/cosmos_visual_alignment/v100_native_relation_evaluation/rollouts/none/clean/clean_t00_i07/first_current_before_guard.npz'
    assert preflight.is_file()
    sources=training['sources'].copy()
    for f in [TRAIN/'plan.json',old,BASE/'evaluation_protocol.json',preflight]:
        # Shared current-only observation is pinned separately below.
        if f.is_relative_to(ROOT):sources[str(f.relative_to(ROOT))]=sha(f)
    for path in BASE.iterdir():
        if path.suffix in ['.py','.sbatch']:sources[str(path.relative_to(ROOT))]=sha(path)
    dependencies=['alignment/v100_native_relation_evaluation/budget.py',
        'alignment/v3/evaluate.py','alignment/v7/evaluate.py','alignment/v33/evaluate.py',
        'alignment/v34/evaluate.py','alignment/v34/evaluate_repair.py','alignment/v34/evaluation_claim.py',
        'alignment/v80_native7500_evaluation/evaluate.py','alignment/v94_parallel_predictive_evaluation/budget.py',
        'alignment/v94_parallel_predictive_evaluation/atomic_scan_recovery/scan.py',
        'alignment/v94_parallel_predictive_evaluation/reset_probe.py',
        'alignment/v94_parallel_predictive_evaluation/result_audit/audit.py',
        'alignment/v94_parallel_predictive_evaluation/full_results/audit.py']
    for name in dependencies:sources[name]=sha(ROOT/name)
    for name in ['isolated_render','run_diagnostic','bind_egl_cuda','evaluate_plus','simulator_logging']:
        spec=importlib.util.find_spec(name);assert spec and spec.origin,name
        f=Path(spec.origin);assert f.is_relative_to(ROOT);sources[str(f.relative_to(ROOT))]=sha(f)
    for f,h in sources.items():assert sha(ROOT/f)==h,f
    execution=dict(utc=now(),family=FAMILY,sources=sources,training_plan_sha256=training['identity_sha256'],
        protocol='alignment/v110_key_selected_evaluation/evaluation_protocol.json',protocol_sha256=protocol['identity_sha256'],
        preflight_current_input=dict(path=str(preflight),sha256=sha(preflight),case_id='clean_t00_i07',
            selection='First fixed clean case by original protocol order, independent of outcome; observation only, never historical actions'),
        one_training_seed=0,completed_training_steps_required=20000,checkpoint_steps_allowed=training['save_steps'],
        automatic_OOD_submission=False,clean_trials=60,max_new_rollouts=420,
        own_asset_limit_bytes=1750000000,new_evaluation_plus_logs_reservation_bytes=1800000000,
        per_case_reservation_bytes=224000000,max_active_trials=2,
        source='Previously exposed20clean+120visualPlus perarm LIBERO10/Long development subset; not fullPlus or unseenfinal',
        stage='CPUcontracts -> actual3maincompletedCPUproof -> freshcapacity -> sameallocation4canonicalresets -> selectedcheckpointv104restore/IPC -> clean60 -> AIreview -> prelockedOOD360',
        interface='Original784current+future-noise; nativeDiT/QVLoRA/videoLoRA/8residualreaders; actual8actionpositions,4steps,8actions,seed7counter reset; no online teacher',
        old_results_reuse=False,failed_step_limit_reruns=False,training_budget_changed=False,
        storage_rule='Startwithmax2active trials underfixed1.75GBassetcap; actualleaseadmission guards transientbytes. Ifstorageblocks, explicitlyaudit/reduceconcurrency orfreshrebudget, never omitcases basedonoutcome.',
        failures='Infraerrors separate, no missingcase policyfailures imputed; failedclaims/leases require authoritative process/Slurm recovery; strictRGB/physicsguard neverrelaxed',
        GPU_restore='not run',new_rollouts=0,training_updates=0)
    execution['identity_sha256']=digest(execution)
    assert not (BASE/'execution_plan.json').exists();write(BASE/'execution_plan.json',execution)
    print('SELECTED_KEY_EVALUATION_CODE_AND_CASES_LOCKED',execution['identity_sha256'],flush=True)


if __name__=='__main__':main()
