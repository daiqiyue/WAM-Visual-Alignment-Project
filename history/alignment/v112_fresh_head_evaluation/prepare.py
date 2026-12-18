"""Lock all cases/code before any new-head control outcome is observed."""
import importlib.util,json,os
from pathlib import Path
from v33.common import ROOT,sha,write,digest,now
from v111_scratch_multilayer_head.common import plan as training_plan
from .common import BASE,FAMILY


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES');training=training_plan()
    old=ROOT/'alignment/v110_key_selected_evaluation/evaluation_protocol.json';prior=json.loads(old.read_text())
    assert len(prior['cases'])==140
    protocol=dict(utc=now(),cases=prior['cases'],arms=['fresh_head'],
        checkpoint_selection='Fixed final20000 of v111; resource yields and historical models excluded; no rollout selection',
        source_case_protocol=str(old.relative_to(ROOT)),source_case_protocol_sha256=prior['identity_sha256'],
        source_case_file_sha256=sha(old),scope=prior['scope'],new_rollouts_submitted=False)
    protocol['identity_sha256']=digest(protocol)
    assert not (BASE/'evaluation_protocol.json').exists();write(BASE/'evaluation_protocol.json',protocol)
    previous=json.loads((old.parent/'execution_plan.json').read_text())
    sources={**previous['sources'],**training['sources']}
    for path in [old,BASE/'evaluation_protocol.json',ROOT/'alignment/v111_scratch_multilayer_head/execution_plan.json',ROOT/'alignment/v100_native_relation_evaluation/full_results/rollouts.csv']:
        sources[str(path.relative_to(ROOT))]=sha(path)
    for path in BASE.iterdir():
        if path.suffix in ['.py','.sbatch']:sources[str(path.relative_to(ROOT))]=sha(path)
    for name in ['isolated_render','run_diagnostic','bind_egl_cuda','evaluate_plus','simulator_logging']:
        spec=importlib.util.find_spec(name);assert spec and spec.origin,name
        path=Path(spec.origin);assert path.is_relative_to(ROOT);sources[str(path.relative_to(ROOT))]=sha(path)
    for name,expected in sources.items():assert sha(ROOT/name)==expected,name
    execution=dict(utc=now(),family=FAMILY,sources=sources,training_plan_sha256=training['identity_sha256'],
        protocol=str((BASE/'evaluation_protocol.json').relative_to(ROOT)),protocol_sha256=protocol['identity_sha256'],
        preflight_current_input=previous['preflight_current_input'],completed_training_steps_required=20000,
        fixed_checkpoint_step=20000,automatic_OOD_submission=False,minimum_clean_successes_for_OOD=18,
        clean_trials=20,max_new_rollouts=140,own_asset_limit_bytes=600000000,clean_asset_limit_bytes=200000000,
        clean_reservation_bytes=220000000,full_reservation_bytes=650000000,
        per_case_reservation_bytes=64000000,max_active_trials=1,
        source='Previously exposed20clean+120visualPlus LIBERO10/Long devcases; not fullPlus or unseenfinal',
        stage='CPUcontracts -> actualhead20kCPUproof + v107all3CPUproof -> freshcapacity retainingpendingv110reserve -> actualreset/restore/IPC -> clean20 -> AIreviewand18/20guard -> freshcapacity -> prelockedOOD120',
        inference='Actual3layersx784tokens; fresh6.538MFP32head/BF16compute; frozenC0; original4steps/8actions/positions0..7/seed7counterreset; no teachers or realfutureinput',
        failures='Retain strict canonicalRGB/physics guards. Infraerrors never policyfailures. Valid520stepfailures never rerun forscore. Preserve unresolved leases until authoritative recovery.',
        storage_rule='No new persistent asset reservation spent before fresh admission. Keep remainingv110reservation and user400GBcap. Actual oldcase byte bound checked onCPU before anynewGPUevaluation.',
        rollout_selection='Final20k only. If clean<18/20, diagnose before OOD; do not swap checkpoints using control outcomes.',
        prior_comparisons='Different head/freeze/exposure/LR from v107; no single-loss causal interpretation. AGRA/SVAMactualintegration remains open.',
        old_results_reuse=False,failed_step_limit_reruns=False,GPU_restore='not run',new_rollouts=0,training_updates=0)
    execution['identity_sha256']=digest(execution)
    assert not (BASE/'execution_plan.json').exists();write(BASE/'execution_plan.json',execution)
    print('FRESH_HEAD_EVALUATION_CASES_CODE_LOCKED',execution['identity_sha256'],flush=True)


if __name__=='__main__':main()
