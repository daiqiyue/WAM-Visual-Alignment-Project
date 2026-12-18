"""Keep the original evaluator, replacing only its read-only byte scanner."""
import argparse
import json
import os
import shutil
from pathlib import Path
import traceback
from v33.common import ROOT,write,sha,digest,now
from . import scan

BASE=Path(__file__).resolve().parent


def plan():
    p=json.loads((BASE/'plan.json').read_text())
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    for name,h in p['sources'].items():assert sha(ROOT/name)==h,name
    return p


def main():
    p=plan();proof=json.loads((BASE/'CPU_verified.json').read_text())
    assert proof['status']=='completed_atomic_scan_reproduction_and_real_outcome_preservation_checks'
    assert proof['plan_sha256']==p['identity_sha256']
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--arm');parser.add_argument('--shard',type=int);parser.add_argument('--resume',action='store_true')
    args,_=parser.parse_known_args()
    assert args.arm=='future' and args.shard==0 and args.resume,'Only the failed future clean shard is authorized by this recovery plan'
    out=BASE/('GPU_'+os.environ['SLURM_JOB_ID']);out.mkdir(exist_ok=False)
    for file in BASE.glob('*.py'):shutil.copyfile(file,out/file.name)
    from v94_parallel_predictive_evaluation import budget,evaluate
    assert budget.used_bytes.__module__=='v94_parallel_predictive_evaluation.budget'
    budget.used_bytes=scan.used_bytes
    manifest=dict(status='running',utc=now(),GPU_job=os.environ['SLURM_JOB_ID'],
        recovery_plan_sha256=p['identity_sha256'],original_execution_plan_sha256=p['execution_plan_sha256'],
        intervention='read-only allocation scan: retry full traversal after .partial atomic rename',
        policy_model_sampler_protocol_and_original_sources_unchanged=True,
        teacher_or_future_inputs_added=False,new_training_updates=0)
    write(out/'status.json',manifest)
    try:
        evaluate.main()
        for row in proof['reusable_future_results']:
            destination=Path(row['destination']);metadata=json.loads((destination/'metadata.json').read_text())
            assert {k:metadata[k] for k in row['outcome']}==row['outcome']
            for name,h in row['immutable_artifact_sha256'].items():assert sha(destination/name)==h,name
            if row['already_enriched']:assert sha(destination/'metadata.json')==row['metadata_sha256']
        manifest.update(status='completed',reused_original_future_outcomes_preserved=True)
    except Exception:
        manifest.update(status='failed',error=traceback.format_exc());raise
    finally:
        manifest.update(finished_utc=now(),atomic_scan_retries=scan.RETRIES)
        write(out/'status.json',manifest)


if __name__=='__main__':main()
