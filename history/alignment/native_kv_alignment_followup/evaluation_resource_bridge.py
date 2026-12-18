"""CPU-aware pending-request maintenance, without changing a policy or a case."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
from time import monotonic, sleep

from .common import BASE, ROOT, digest, done, read, sha, write
from .evaluation_queue_bridge import allowed, duration, inspect

OUT = BASE/'evaluation_cpu_fragment'


def time_updates(fields):
    cores = int(fields['CPUs/Task'])
    assert cores in (4,8), cores
    target = '01:00:00' if cores == 4 else '00:40:00'
    updates = []
    if duration(fields['TimeLimit']) != duration(target):
        updates.append('TimeLimit='+target)
    if fields.get('TimeMin') not in (None,'N/A') and duration(fields['TimeMin']) > duration(target):
        updates.append('TimeMin='+target)
    if cores == 4 and int(fields['MinCPUsNode']) != 4:
        updates.append('MinCPUsNode=4')
    return updates


def main():
    assert os.environ['SLURM_JOB_ID'].isdecimal() and not os.environ.get('CUDA_VISIBLE_DEVICES')
    original = read(BASE/'evaluation_queue_bridge/plan.json')
    assert original['identity_sha256'] == digest({k:v for k,v in original.items() if k != 'identity_sha256'})
    done(original['cpu_job'])
    for name, value in original['source_sha256'].items():
        assert sha(ROOT/name) == value, name
    verified = read(BASE/'training_verified.json')
    done(verified['audit_job'])
    assert verified['completed'] and verified['plan'] == original['original_training_plan']
    expected = verified['result']['checkpoint']['sha256']
    assert sha(BASE/'development_contract.json') == original['immutable_case_contract_sha256']
    admission = read(OUT/'admission.json')
    assert admission['job'] == '7270767' and admission['science_plan'] == verified['plan']
    fixture = dict(JobId='1',Account='ece',UserId='researcher('+str(os.getuid())+')',
          Command=str(BASE/'EVAL_GPU.sbatch'),JobState='PENDING',Reason='Priority',
          Priority='1',Partition='coe-gpu',QOS='coe-ice',TimeLimit='00:40:00',
          TimeMin='N/A',MinCPUsNode='8',**{'CPUs/Task':'4'})
    assert allowed(fixture,'1')
    assert time_updates(fixture) == ['TimeLimit=01:00:00','MinCPUsNode=4']
    assert time_updates(dict(fixture,**{'CPUs/Task':'8','TimeLimit':'01:20:00'})) == ['TimeLimit=00:40:00']
    assert time_updates(dict(fixture,TimeLimit='01:00:00',MinCPUsNode='4')) == []
    for changes in ({'JobState':'RUNNING'},{'Reason':'JobHeldUser'},{'Priority':'0'},
                    {'Command':'/tmp/other-project.sbatch'},{'UserId':'someone(1)'},
                    {'Account':'other'}):
        assert not allowed(dict(fixture,**changes),'1')
    write(OUT/'replacement_bridge_admission.json',dict(cpu_job=os.environ['SLURM_JOB_ID'],
          source_sha256=sha(Path(__file__)),original_plan=original['identity_sha256'],
          cpu4_time60_and_min4_cpu8_time40_fixtures_passed=True,
          running_held_other_project_other_user_rejected=True,
          original_case_model_protocol_checkpoint_unchanged=True,
          mutation_waits_for_confirmed_old_helper_disposition=True))
    started = monotonic()
    while not (OUT/'old_helper_disposition.json').exists():
        assert monotonic()-started < 600, 'Old helpers were not disposed; no request was changed'
        sleep(10)
    disposition = read(OUT/'old_helper_disposition.json')
    assert set(disposition['jobs']) == {'7265582','7267021'}
    for job in disposition['jobs']:
        actual = subprocess.check_output(['sacct','-X','-n','-P','-j',job,'-o','JobIDRaw,State,ExitCode'],text=True).strip().split('|')
        assert actual[0] == job and actual[1].split()[0] in ('CANCELLED','COMPLETED'), actual
    while monotonic()-started < 11.5*3600:
        summary = BASE/'development/summary.json'
        if summary.exists():
            assert read(summary)['new_scored_rollouts'] == 140
            write(OUT/'replacement_bridge_status.json',dict(cpu_job=os.environ['SLURM_JOB_ID'],status='full140_completed'))
            return
        dispatch = BASE/'development/dispatch.json'
        if dispatch.exists():
            for shard,job in read(dispatch)['jobs'].items():
                assert str(shard) in {str(i) for i in range(7)}
                fields = inspect(job)
                if not allowed(fields,job):
                    continue
                operations = []
                updates = time_updates(fields)
                if updates:
                    operations.append(updates)
                if (fields['Partition'],fields['QOS']) == ('ice-gpu','coc-ice'):
                    operations.append(['Partition=coe-gpu','QOS=coe-ice'])
                # Keep time/minCPU independent of a QOS submit-cap rejection.
                for updates in operations:
                    before = inspect(job)
                    if not allowed(before,job):
                        break
                    result = subprocess.run(['scontrol','update','JobId='+str(job),*updates],text=True,capture_output=True)
                    event = dict(utc=datetime.now(timezone.utc).isoformat(),job=job,shard=int(shard),
                         before=before,requested=updates,returncode=result.returncode,
                         stderr=result.stderr,after=inspect(job),checkpoint_sha256=expected)
                    with (OUT/'replacement_bridge_events.jsonl').open('a') as stream:
                        stream.write(json.dumps(event)+'\n')
                    print('OWN_PENDING_CPU_AWARE_QUEUE_UPDATE',job,result.returncode,updates,flush=True)
        write(OUT/'replacement_bridge_status.json',dict(cpu_job=os.environ['SLURM_JOB_ID'],
              status='watching_own_pending_requests',utc=datetime.now(timezone.utc).isoformat(),
              new_gpu_jobs=0,new_rollouts=0))
        sleep(30)
    write(OUT/'replacement_bridge_status.json',dict(status='observation_window_ended_not_evaluation_failure'))


if __name__ == '__main__':
    main()
