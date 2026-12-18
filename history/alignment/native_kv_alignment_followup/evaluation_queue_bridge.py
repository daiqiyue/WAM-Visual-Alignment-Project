"""Move only this trial's pending evaluation jobs to an authorized H100 queue.

No sbatch calls, result writes, cancellation, release of held jobs, or model
operations. The existing frozen evaluator retains all scoring and retry logic.
"""

from argparse import ArgumentParser
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import re
import subprocess
from time import monotonic,sleep

from .common import BASE,ROOT,digest,done,read,sha,write


OUT=BASE/'evaluation_queue_bridge'
SCRIPT=BASE/'EVAL_GPU.sbatch'


def inspect(job):
    assert str(job).isdecimal()
    result=subprocess.run(['scontrol','show','job',str(job),'-o'],text=True,capture_output=True)
    if result.returncode:
        return None
    return dict(x.split('=',1) for x in result.stdout.split() if '=' in x)


def allowed(fields,job):
    return bool(fields and fields.get('JobId')==str(job) and fields.get('Account')=='ece'
                and re.search(r'\('+str(os.getuid())+r'\)$',fields.get('UserId',''))
                and fields.get('Command')==str(SCRIPT)
                and fields.get('JobState')=='PENDING'
                and fields.get('Reason') not in ('JobHeldUser','JobHeldAdmin')
                and fields.get('Priority')!='0'
                and (fields.get('Partition'),fields.get('QOS')) in
                    {('ice-gpu','coc-ice'),('coe-gpu','coe-ice')})


def duration(value):
    day,clock=value.split('-',1) if '-' in value else ('0',value)
    h,m,s=map(int,clock.split(':'))
    return int(day)*86400+3600*h+60*m+s


def admit():
    assert not (OUT/'plan.json').exists()
    archived=ROOT/'alignment/v216_contact_direct/development/matched_native/dispatch.json'
    jobs=read(archived)['jobs']
    accounting=subprocess.check_output(['sacct','-X','-n','-P','-j',','.join(jobs.values()),
               '-o','JobIDRaw,State,ElapsedRaw,Partition,QOS,NodeList'],text=True).strip()
    rows=[line.split('|') for line in accounting.splitlines()]
    assert {r[0] for r in rows}==set(jobs.values()) and all(r[1]=='COMPLETED' for r in rows)
    maximum=max(int(r[2]) for r in rows)
    assert maximum==843 and 2*maximum<2400
    # Real primary handle must be rejected even though it belongs to this trial.
    primary=inspect('7262336')
    assert primary is not None and not allowed(primary,'7262336')
    fixture=dict(primary,JobId='1',Command=str(SCRIPT),JobState='PENDING',Reason='Priority',Priority='1')
    assert allowed(fixture,'1')
    for change in ({'Command':'/tmp/unrelated.sbatch'},{'Reason':'JobHeldUser'},{'Priority':'0'},
                   {'JobState':'RUNNING'},{'Account':'unrelated'},{'UserId':'unrelated(1)'}):
        assert not allowed(dict(fixture,**change),'1')
    assert duration('00:40:00')==2400 and duration('1-00:00:00')==86400
    p=dict(cpu_job=os.environ['SLURM_JOB_ID'],utc=datetime.now(timezone.utc).isoformat(),
           original_training_plan=read(BASE/'segmented_plan.json')['identity_sha256'],
           immutable_case_contract_sha256=sha(BASE/'development_contract.json'),
           archived_reference_jobs=jobs,archived_reference_accounting=accounting,
           longest_archived_same_interface_shard_seconds=maximum,
           evaluation_pending_wall_limit_seconds=2400,
           pending_only=True,may_move_only_to=('coe-gpu','coe-ice'),
           no_submission_cancellation_or_release=True,no_result_or_dispatch_file_writes=True,
           live_primary_and_held_running_unrelated_jobs_rejected=True,
           source_sha256={str(x.relative_to(ROOT)):sha(x) for x in
                 (Path(__file__),BASE/'EVALUATION_QUEUE_CPU.sbatch',SCRIPT)})
    p['identity_sha256']=digest(p)
    write(OUT/'plan.json',p)
    print('EVALUATION_QUEUE_BRIDGE_ADMITTED_NO_GPU_MUTATION',p['identity_sha256'],flush=True)


def run():
    p=read(OUT/'plan.json')
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    done(p['cpu_job'])
    for name,value in p['source_sha256'].items():
        assert sha(ROOT/name)==value,name
    assert sha(BASE/'development_contract.json')==p['immutable_case_contract_sha256']
    verified=read(BASE/'training_verified.json')
    done(verified['audit_job'])
    assert verified['completed'] and verified['plan']==p['original_training_plan']
    expected=verified['result']['checkpoint']['sha256']
    limit=p['evaluation_pending_wall_limit_seconds']
    started=monotonic()
    while monotonic()-started<11.5*3600:
        summary=BASE/'development/summary.json'
        if summary.exists():
            result=read(summary)
            assert result['new_scored_rollouts']==140
            write(OUT/'status.json',dict(status='fixed140_summary_present',cpu_job=os.environ['SLURM_JOB_ID'],new_rollouts_by_bridge=0))
            return
        plan=BASE/'development/plan.json'
        dispatch=BASE/'development/dispatch.json'
        if plan.exists() and dispatch.exists():
            ep=read(plan)
            assert ep['point']['receipt']['sha256']==expected
            for shard,job in read(dispatch)['jobs'].items():
                assert str(shard) in {str(i) for i in range(7)}
                fields=inspect(job)
                if not allowed(fields,job):
                    continue
                updates=[]
                if duration(fields['TimeLimit'])>limit:
                    updates.append('TimeLimit=00:40:00')
                    if fields.get('TimeMin') not in (None,'N/A') and duration(fields['TimeMin'])>limit:
                        updates.append('TimeMin=00:40:00')
                if (fields['Partition'],fields['QOS'])==('ice-gpu','coc-ice'):
                    updates.extend(('Partition=coe-gpu','QOS=coe-ice'))
                if not updates:
                    continue
                result=subprocess.run(['scontrol','update','JobId='+str(job),*updates],text=True,capture_output=True)
                event=dict(utc=datetime.now(timezone.utc).isoformat(),job=job,shard=int(shard),before=fields,
                           requested=updates,returncode=result.returncode,stderr=result.stderr,
                           after=inspect(job),checkpoint_sha256=expected)
                with (OUT/'events.jsonl').open('a') as stream:
                    stream.write(json.dumps(event)+'\n')
                print('OWN_PENDING_EVALUATION_QUEUE_UPDATE',job,result.returncode,updates,flush=True)
        write(OUT/'status.json',dict(status='watching_only_own_pending_evaluation',cpu_job=os.environ['SLURM_JOB_ID'],
              utc=datetime.now(timezone.utc).isoformat(),fixed_cases=140,new_gpu_jobs_by_bridge=0,new_rollouts_by_bridge=0))
        sleep(30)
    write(OUT/'status.json',dict(status='observation_window_ended_not_a_job_terminal_claim',
          cpu_job=os.environ['SLURM_JOB_ID'],new_rollouts_by_bridge=0))


if __name__=='__main__':
    assert os.environ['SLURM_JOB_ID'].isdecimal() and not os.environ.get('CUDA_VISIBLE_DEVICES')
    cli=ArgumentParser()
    cli.add_argument('stage',choices=('admit','run'))
    {'admit':admit,'run':run}[cli.parse_args().stage]()
