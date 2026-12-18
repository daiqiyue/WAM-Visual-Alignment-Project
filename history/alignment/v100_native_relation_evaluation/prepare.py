"""Freeze evaluation execution code now; no model readiness inferred from jobs."""
import json,os,importlib.util
from pathlib import Path
from v33.common import ROOT,sha,write,digest,now
from .common import BASE,TRAIN


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    training=json.loads((TRAIN/'plan.json').read_text());source=TRAIN/'evaluation_protocol.json';protocol=json.loads(source.read_text())
    assert protocol['selected_checkpoint_step']==5000 and len(protocol['cases'])==140
    sources=dict(training['sources']);sources[str((TRAIN/'plan.json').relative_to(ROOT))]=sha(TRAIN/'plan.json')
    sources[str(source.relative_to(ROOT))]=sha(source)
    for p in BASE.iterdir():
        if p.suffix in ['.py','.sbatch']:sources[str(p.relative_to(ROOT))]=sha(p)
    for f in ['alignment/v3/evaluate.py','alignment/v7/evaluate.py','alignment/v33/evaluate.py','alignment/v34/evaluate.py',
              'alignment/v34/evaluate_repair.py','alignment/v34/evaluation_claim.py','alignment/v80_native7500_evaluation/evaluate.py',
              'alignment/v94_parallel_predictive_evaluation/budget.py','alignment/v94_parallel_predictive_evaluation/atomic_scan_recovery/scan.py',
              'alignment/v94_parallel_predictive_evaluation/reset_probe.py','alignment/v94_parallel_predictive_evaluation/result_audit/audit.py',
              'alignment/v94_parallel_predictive_evaluation/full_results/audit.py']:
        sources[f]=sha(ROOT/f)
    for name in ['isolated_render','run_diagnostic','bind_egl_cuda','evaluate_plus','simulator_logging']:
        spec=importlib.util.find_spec(name);assert spec and spec.origin,name
        path=Path(spec.origin);assert path.is_relative_to(ROOT),path
        sources[str(path.relative_to(ROOT))]=sha(path)
    for f,h in sources.items():assert sha(ROOT/f)==h,f
    plan=dict(utc=now(),family='v100_native_relation',sources=sources,training_plan_sha256=training['identity_sha256'],
        protocol=str(source.relative_to(ROOT)),protocol_sha256=protocol['identity_sha256'],selected_step=5000,
        automatic_OOD_submission=False,clean_trials=60,max_new_rollouts=420,one_training_seed=0,
        own_asset_limit_bytes=2100000000,new_evaluation_plus_logs_reservation_bytes=2150000000,
        source='Previously locked exposedLIBERO10/Long development, not v3final/fullPlus or unseenfinal',
        actual_GPU_restore='not run',policy_protocol='Originalnative784+8residualreaders,9queries withunchanged8actionpositions; no32reader; fourstep/8actions/seed7counter reset',
        failure_rule='Do not count infrastructure failure as policy failure or rerun valid step-limit failures; failed claims/leases require explicit authoritative recovery.',
        scanner='OriginalBudget with previously validated bounded full rescan after atomic.partial rename; permanent deletions still fail.',
        stage='prepareCPUtests -> actualall3trainingCPUproof -> freshcapacity -> sameallocation4canonicalresets -> real5000restore/IPC -> 60clean -> review -> locked360OOD',
        walltime='2h/evaluation job; ece/coe-gpu/coe-ice H100 CPUplatinum8462y+,8CPU96GB; no cumulativeGPUhourlimit')
    plan['identity_sha256']=digest(plan);assert not (BASE/'execution_plan.json').exists();write(BASE/'execution_plan.json',plan)
    print('EXECUTION_FROZEN',plan['identity_sha256'],flush=True)


if __name__=='__main__':main()
