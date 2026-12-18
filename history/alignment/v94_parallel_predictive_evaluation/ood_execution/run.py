"""Use the frozen evaluator with the CPU-verified atomic scan fix only."""
import argparse
import json
import os
from pathlib import Path
import shutil
import traceback
from v33.common import ROOT,sha,digest,write,now

BASE=Path(__file__).resolve().parent


def plan():
    p=json.loads((BASE/'plan.json').read_text())
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    for name,h in p['sources'].items():assert sha(ROOT/name)==h,name
    return p


def main():
    p=plan();cpu=json.loads((BASE/'CPU_admitted.json').read_text())
    assert cpu['status']=='completed_OOD_matrix_source_and_capacity_checks' and cpu['plan_sha256']==p['identity_sha256']
    parser=argparse.ArgumentParser(add_help=False);parser.add_argument('--arm');parser.add_argument('--shard',type=int)
    args,_=parser.parse_known_args()
    index=int(os.environ['SLURM_ARRAY_TASK_ID']);assert index in range(18)
    assignment=p['matrix'][index];assert args.arm==assignment['arm'] and args.shard==assignment['shard']
    assert args.shard in range(1,7),'Never rerun completed clean shard0'
    out=BASE/'attempts'/args.arm/f'shard{args.shard}'/('GPU_'+os.environ['SLURM_JOB_ID']);out.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(__file__,out/'run.py')
    from v94_parallel_predictive_evaluation.atomic_scan_recovery import scan
    from v94_parallel_predictive_evaluation import budget,evaluate
    assert budget.used_bytes.__module__=='v94_parallel_predictive_evaluation.budget'
    budget.used_bytes=scan.used_bytes
    status=dict(status='running',utc=now(),GPU_job=os.environ['SLURM_JOB_ID'],array_job=os.environ['SLURM_ARRAY_JOB_ID'],
        array_index=index,node=os.environ.get('SLURMD_NODENAME'),arm=args.arm,shard=args.shard,
        OOD_plan_sha256=p['identity_sha256'],original_execution_plan_sha256=p['execution_plan_sha256'],
        selected_checkpoint_step=5000,policy_and_original_sources_unchanged=True,
        infrastructure_adapter='CPU-verified complete rescan after atomic .partial rename',new_training_updates=0)
    write(out/'status.json',status)
    try:
        evaluate.main()
        status['status']='completed'
    except Exception:
        status.update(status='failed',error=traceback.format_exc());raise
    finally:
        status.update(finished_utc=now(),atomic_scan_retries=scan.RETRIES);write(out/'status.json',status)


if __name__=='__main__':main()
