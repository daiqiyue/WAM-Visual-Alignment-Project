"""Resume only the zero-policy failed aligned shard on prior-qualified resources.

Reuse the original scorer and already tested lock alias. Only pending submission
resource flags move to an authorized COE node; no physics or RGB guard changes.
"""
import argparse
from datetime import datetime,timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
from unittest.mock import patch
from policy_reference_alignment.common import BASE,ROOT,ASSETS,read,write,sha,digest

HERE=Path(__file__).resolve().parent
FIRST=BASE/'recovery_eval_7291543'
ARM='reference_and_KV'
OUT=BASE/'evaluations'/ARM/'development'
TARGET='compute-node'


def prepare():
    assert not (HERE/'contract.json').exists()
    from policy_reference_alignment.recovery_eval_7291543.launch import checked
    prior=checked()
    failed=read(OUT/'shard0/GPU_7292023/status.json')
    assert failed['status']=='infrastructure_error' and failed['phase']=='reset' and failed['results']==[]
    assert 'Canonical renderer reset mismatch' in failed['error']
    for job in ('7292023','7291937'):
        raw=subprocess.check_output(['sacct','-X','-n','-P','-j',job,'-o','JobIDRaw,State,ExitCode,ElapsedRaw'],text=True)
        assert job+'|FAILED|1:0|' in raw
    dispatch=read(OUT/'dispatch.json');assert dispatch['jobs']=={'0':'7292023'} and dispatch['status']=='evaluation_terminal_requires_review'
    assert not list(OUT.glob('verified_shard*.json'))
    assert not list((ASSETS/'evaluation'/ARM).rglob('result.json'))
    diagnostic=read(BASE/'renderer_diag_gpu5/LATEST.json');assert sha(diagnostic['summary'])==diagnostic['sha256']
    result=read(diagnostic['summary']);assert result['canonical_passing_processes']==result['requested_processes']==2
    previous=ROOT/'alignment/native_kv_weight_followup/development/shard1/GPU_7281640/reset/completed.json'
    assert read(previous)['all_four_exact']
    node=subprocess.check_output(['scontrol','show','node',TARGET,'-o'],text=True)
    assert 'Partitions=coe-gpu' in node and 'H100' in node and 'platinum8462y+' in node
    assert 'DRAIN' not in node and 'DOWN' not in node
    before=HERE/'original_failure';before.mkdir()
    files=[Path(__file__),HERE/'CPU.sbatch',FIRST/'contract.json',FIRST/'launch.py',FIRST/'GPU.sbatch',
        OUT/'plan.json',Path(diagnostic['summary']),previous,
        BASE/'renderer_diag_gpu5/GPU_7292204/assigned_device_readonly.json']
    for number,path in enumerate([OUT/'dispatch.json',OUT/'shard0/GPU_7292023/status.json',FIRST/'gpu-7292023.log',FIRST/'cpu-7291937.log']):
        copy=before/f'{number}_{path.name}';shutil.copyfile(path,copy);files.append(copy)
    write(before/'resource_observation.json',dict(actual_node=node,selection='Prior exact-reset qualification plus current CPU/GPU availability; no policy outcome used to choose resources.'))
    contract=dict(utc=datetime.now(timezone.utc).isoformat(),arm=ARM,old_failed_GPU='7292023',old_failed_CPU='7291937',
        original_eval_plan=read(OUT/'plan.json')['identity_sha256'],prior_lock_recovery_contract=prior['identity_sha256'],
        failed_GPU_seconds=508,policy_actions_in_failed_attempt=0,new_case_selection=False,
        target_node=TARGET,partition='coe-gpu',qos='coe-ice',account='ece',
        change='Only Slurm resource flags. Same already-tested claim alias, same scorer/checkpoint/cases/noise/precision/physics/strict RGB checks.',
        renderer_cause='Unresolved; GPU5 failed twice while fresh allocatedGPU6 passed8/8. Association does not establish a hardware cause.',
        sources={str(f.relative_to(ROOT)):sha(f) for f in files})
    contract['identity_sha256']=digest(contract);write(HERE/'contract.json',contract)


def main():
    contract=read(HERE/'contract.json');assert contract['identity_sha256']==digest({k:v for k,v in contract.items() if k!='identity_sha256'})
    assert all(sha(ROOT/name)==h for name,h in contract['sources'].items())
    from policy_reference_alignment import development
    with (HERE/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not (HERE/'handoff.json').exists(),'Review an existing recovery instead of blindly clearing jobs'
        for job in ('7292023','7291937'):
            raw=subprocess.check_output(['sacct','-X','-n','-P','-j',job,'-o','JobIDRaw,State,ExitCode'],text=True)
            assert job+'|FAILED|1:0' in raw
        with (OUT/'dispatch.lock').open('a') as original_lock:
            fcntl.flock(original_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            state=read(OUT/'dispatch.json');assert state['jobs']=={'0':'7292023'} and state['status']=='evaluation_terminal_requires_review'
            assert not list(OUT.glob('verified_shard*.json'))
            assert not (OUT/'evaluation_claims/reference_and_kv/shard0').exists()
            current=dict(state);current['jobs']={};current.pop('eval_terminal',None)
            current.update(status='reviewed_zero_policy_resource_recovery',prior_failed_job='7292023',
                resource_recovery_contract=contract['identity_sha256'],cpu_job=os.environ['SLURM_JOB_ID'])
            write(OUT/'dispatch.json',current);write(HERE/'handoff.json',dict(before=state,after=current))
        real_run=subprocess.run
        def route(command,*args,**kwargs):
            adapted=command
            if isinstance(command,list) and command and command[0]=='sbatch' and str(BASE/'EVAL_GPU.sbatch') in command:
                assert command[-2]==ARM and command[-1] in [str(i) for i in range(7)]
                assert '--nodelist=compute-node' in command
                adapted=[x for x in command if not x.startswith('--nodelist=') and not x.startswith('--partition=') and not x.startswith('--qos=')]
                adapted=[str(FIRST/'GPU.sbatch') if x==str(BASE/'EVAL_GPU.sbatch') else x for x in adapted]
                adapted[2:2]=['--nodelist='+TARGET,'--partition=coe-gpu','--qos=coe-ice']
            result=real_run(adapted,*args,**kwargs)
            if adapted is not command:
                with (HERE/'GPU_submissions.jsonl').open('a',buffering=1) as log:
                    log.write(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),shard=command[-1],command=adapted,
                        returncode=result.returncode,stdout=result.stdout,stderr=result.stderr,contract=contract['identity_sha256']))+'\n')
            return result
        with patch.object(subprocess,'run',route):development.execute(ARM,None)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=('prepare','dispatch'));args=parser.parse_args()
    if args.stage=='prepare':prepare()
    else:main()
