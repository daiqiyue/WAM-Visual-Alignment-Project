"""Finite CPU finalization and conditional clean control; never retries or trains."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]

def read(path):
    return json.loads(path.read_text()) if path.exists() else None

def write(path, value):
    path.write_text(json.dumps(value, indent=2)+'\n')

def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(8*1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()

def accounting(job):
    raw=subprocess.run(['sacct','-j',str(job),'-nP','-X','--format=JobIDRaw,State,ElapsedRaw,ExitCode'],
                       capture_output=True,text=True,check=True,timeout=30).stdout.strip()
    fields=raw.splitlines()[0].split('|')
    return dict(job_id=fields[0],state=fields[1],GPU_seconds=int(fields[2]),exit_code=fields[3],raw=raw)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['training','control']);args=parser.parse_args()
    plan=read(BASE/'evidence/adequacy_plan.json')
    jobs=read(BASE/'evidence/adequacy_jobs.json')
    record_path=BASE/'evidence/adequacy_progress.json'
    record=read(record_path) or {}
    train_out=BASE/'outputs'/plan['label']/'multilayer_baseline/seed0'
    status=read(train_out/'status.json')
    if args.stage=='training':
        record['training_accounting']=accounting(jobs['training_job'])
        record['training_status']=status
        valid=(record['training_accounting']['state']=='COMPLETED' and status is not None
               and status['status']=='completed' and status['updates_completed']==5000
               and status['resume_test']['passed'])
        if not valid:
            record['decision']='training did not complete its fixed contract; clean control not run; no retry'
            if status and status['status']=='running':
                status.update(status='failed',error='Slurm ended before the full training contract completed; see adequacy_progress.json')
                write(train_out/'status.json',status)
        else:
            target=BASE/'evidence/adequacy_control_plan.json'
            assert not target.exists() and 'control_job' not in jobs,'Refuse duplicate control submission'
            for relative,digest in plan['evaluation_sources'].items():assert sha(ROOT/relative)==digest
            checkpoint=train_out/'step_05000_locked.pt';assert checkpoint.exists()
            model=dict(mode='multilayer_baseline',training_seed=0,step=5000,checkpoint=str(checkpoint),
                       shared_checkpoint=str(checkpoint.resolve()),sha256=sha(checkpoint))
            control=dict(models=[model],cases=plan['clean_cases'],trials_per_model=4,max_new_rollouts=4,
                         sources=plan['evaluation_sources'],role='4/10-task exposed clean development adequacy check',
                         policy_seed=7,training_plan_sha256=plan['identity_sha256'])
            control['identity_sha256']=hashlib.sha256(json.dumps(control,sort_keys=True,separators=(',',':')).encode()).hexdigest()
            write(target,control)
            job=subprocess.run(['sbatch','--parsable',str(BASE/'evaluate_adequacy.sbatch')],cwd=ROOT,
                               capture_output=True,text=True,check=True).stdout.strip().split(';')[0]
            jobs['control_job']=job
            final=subprocess.run(['sbatch','--parsable','--dependency=afterany:'+job,
                                  str(BASE/'finalize_adequacy.sbatch'),'control'],cwd=ROOT,
                                 capture_output=True,text=True,check=True).stdout.strip().split(';')[0]
            jobs['control_finalizer_job']=final;write(BASE/'evidence/adequacy_jobs.json',jobs)
            record['decision']='5000-step training and exact restore completed; fixed four clean trials submitted'
            record['control_status']='submitted; not completed'
    else:
        record['control_accounting']=accounting(jobs['control_job'])
        out=BASE/'outputs/adequacy5000_control_attempt0/multilayer_baseline/seed0'
        observed=read(out/'status.json');record['control_status']=observed
        results=[]
        for case in plan['clean_cases']:
            meta=read(out/'clean'/case['case_id']/'metadata.json')
            results.append(dict(case_id=case['case_id'],status=None if meta is None else meta.get('status'),
                                success=None if meta is None or meta.get('status')!='completed' else meta.get('success')))
        record['control_results']=results
        complete=bool(observed and observed['status']=='completed' and len(observed['results'])==4
                      and record['control_accounting']['state']=='COMPLETED')
        record['control_completed']=complete
        record['control_successes']=sum(bool(r['success']) for r in results) if complete else None
        record['decision']='No teacher/S-VAM expansion is automatic; assess the fixed baseline adequacy evidence first.'
    record['updated_UTC']=datetime.now(timezone.utc).isoformat();write(record_path,record)
    subprocess.run(['python3',str(BASE/'refresh_report.py')],cwd=ROOT,check=True)
    # This stage-specific entry remains readable even if the general summary changes.
    report=['# Baseline action-head training adequacy','',
            'This is a separate bounded continuation, not a rerun of v3 or the 500-step comparison.',
            '', '```json',json.dumps(record,indent=2),'```','']
    (BASE/'adequacy_report.md').write_text('\n'.join(report))
    print(json.dumps(record,indent=2))

if __name__=='__main__':main()
