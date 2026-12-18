"""Release recovery GPU reservations only after authoritative terminal states."""
import fcntl
import json
import os
from pathlib import Path
import pwd
import subprocess
import time
import traceback

from v33.common import ROOT, sha, write, now

BASE=Path(__file__).resolve().parent
TERMINAL={'COMPLETED','FAILED','CANCELLED','TIMEOUT','PREEMPTED','NODE_FAIL',
          'BOOT_FAIL','OUT_OF_MEMORY','DEADLINE','REVOKED','SPECIAL_EXIT','LAUNCH_FAILED'}


def command(argv,record,allow_finished_array_warnings=False):
    row=dict(argv=argv,started_ns=time.time_ns())
    record['commands'].append(row)
    write(record['path'],record)
    r=subprocess.run(argv,text=True,capture_output=True,timeout=30)
    row.update(returncode=r.returncode,stdout=r.stdout,stderr=r.stderr)
    write(record['path'],record)
    if r.returncode!=0:
        lines=[line.strip() for line in r.stderr.splitlines() if line.strip()]
        accepted=allow_finished_array_warnings and bool(lines) and all(
            line.startswith('7166616_') and line.endswith(': Job has already finished') for line in lines)
        assert accepted,(argv,r.stdout,r.stderr)
        # Slurm may update the live array and report already-terminal children.
        # Acceptance additionally requires the explicit post-read in main().
        row['completed_children_warnings_only']=True
        write(record['path'],record)
    return r.stdout


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES'),'CPU coordinator only'
    out=BASE/('CPU_'+os.environ['SLURM_JOB_ID']);out.mkdir(exist_ok=False)
    record=dict(status='running',utc=now(),CPU_job=os.environ['SLURM_JOB_ID'],
        path=str(out/'status.json'),source_sha256=sha(__file__),commands=[],
        allowed_mutation='ArrayTaskThrottle on own7166616 only; no model/case/scientific changes',
        new_training_updates=0,new_rollouts=0)
    write(record['path'],record)
    try:
        # Two completion callbacks may run together; serialize snapshots/updates.
        with (BASE/'update.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            plan=json.loads((ROOT/'alignment/v94_parallel_predictive_evaluation/ood_execution/plan.json').read_text())
            assert plan['max_concurrent_tasks']==4
            raw=command(['sacct','-j','7166799','-X','-n','-P','--format=JobID,State'],record)
            states={}
            for line in raw.splitlines():
                fields=line.strip().split('|')
                if len(fields)>=2 and fields[0] in ('7166799_1','7166799_4'):
                    states[fields[0]]=fields[1].split()[0].rstrip('+')
            # Missing/transient accounting never frees a reservation optimistically.
            assert set(states)=={'7166799_1','7166799_4'},('Unresolved recovery accounting',raw)
            user=pwd.getpwuid(os.getuid()).pw_name
            live=command(['squeue','--array','-h','-u',user,'-o','%i|%T'],record)
            live_recovery={line.split('|')[0].strip() for line in live.splitlines()
                           if line.split('|')[0].strip() in states}
            unresolved=sum(state not in TERMINAL or job in live_recovery for job,state in states.items())
            desired=4-unresolved
            assert 2<=desired<=4 and desired+unresolved==4
            record.update(recovery_states=states,live_recovery_handles=sorted(live_recovery),remaining_recovery_reservations=unresolved,
                          desired_main_array_throttle=desired)
            raw=command(['squeue','--array','-h','-j','7166616','-o','%i|%T'],record)
            pending=[line.split('|')[0].strip() for line in raw.splitlines() if line.strip().endswith('|PENDING')]
            if not pending:
                record.update(status='completed_no_pending_main_tasks_no_update',throttle_changed=False)
            else:
                target=pending[-1]
                assert target.startswith('7166616_') and target.split('_')[1].isdigit()
                before=command(['scontrol','show','job',target,'-o'],record)
                assert 'ArrayJobId=7166616 ' in before
                assert f"UserId={pwd.getpwuid(os.getuid()).pw_name}(" in before
                for text in ['JobName=v94-fixed5000-OOD ','Account=ece ','QOS=coe-ice ',
                             'Partition=coe-gpu ','Requeue=0 ','gpu:h100=1']:
                    assert text in before,text
                fields=dict(token.split('=',1) for token in before.split() if '=' in token)
                previous=int(fields['ArrayTaskThrottle'])
                assert previous in (2,3,4)
                assert previous<=desired,'Never reduce a later callback based on stale state'
                if previous<desired:
                    command(['scontrol','update','JobId=7166616',f'ArrayTaskThrottle={desired}'],record,
                            allow_finished_array_warnings=True)
                    after=command(['scontrol','show','job',target,'-o'],record)
                    assert f'ArrayTaskThrottle={desired} ' in after
                record.update(status='completed_authoritative_recovery_reservation_release',
                              previous_main_array_throttle=previous,throttle_changed=previous<desired,
                              total_possible_concurrent_evaluation_tasks=desired+unresolved)
            write(record['path'],record)
    except Exception:
        record.update(status='failed_conservative_no_policy_restart',error=traceback.format_exc());raise
    finally:
        record['finished_utc']=now();write(record['path'],record)


if __name__=='__main__':main()
