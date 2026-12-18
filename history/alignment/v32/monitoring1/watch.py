"""Lightweight live handle observer; submits a CPU snapshot only after actual save."""
import argparse
import datetime
import json
import os
import subprocess
import time
from .common import HERE,BASE,read,sha,full_directory


def main():
    p=argparse.ArgumentParser();p.add_argument('--step',type=int,required=True);p.add_argument('--seconds',type=int,default=1200);args=p.parse_args()
    plan=read(HERE/'evidence/plan.json');proof=read(HERE/'evidence/CPU_preflight.json')
    assert proof['passed'] and proof['plan_sha256']==plan['identity_sha256'] and args.step in plan['milestones']
    # This login-node observer hashes only its small source; heavy provenance checks run on the CPU node.
    assert sha(HERE/'watch.py')==plan['sources'][str((HERE/'watch.py').relative_to(BASE.parents[1]))]
    receipt=HERE/'evidence'/f'observation{args.step:05d}.json';assert not receipt.exists()
    identity=dict(state='running_readonly_observer',PID=os.getpid(),source_GPU=plan['full_GPU'],target_step=args.step,
        source_sha256=sha(HERE/'watch.py'),started_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),new_GPU_jobs=0,new_rollouts=0)
    with receipt.open('x') as f:json.dump(identity,f,indent=2);f.write('\n')
    deadline=time.monotonic()+args.seconds;directory=full_directory()
    while time.monotonic()<deadline:
        try:
            raw=subprocess.check_output(['sacct','-nXP','-j',plan['full_GPU'],'--format=JobIDRaw,State,ElapsedRaw,ExitCode'],text=True,timeout=20)
        except (subprocess.CalledProcessError,subprocess.TimeoutExpired) as error:
            identity.update(last_poll_error=repr(error),last_checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat())
            receipt.write_text(json.dumps(identity,indent=2)+'\n');time.sleep(30);continue
        rows=[v.split('|') for v in raw.splitlines() if v.split('|')[0]==plan['full_GPU']]
        if not rows:
            identity.update(last_poll_error='No accounting row; not a terminal GPU claim',last_checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat())
            receipt.write_text(json.dumps(identity,indent=2)+'\n');time.sleep(30);continue
        job=rows[0];identity.update(last_sacct=raw,last_checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat())
        terminal={'FAILED','CANCELLED','TIMEOUT','NODE_FAIL','OUT_OF_MEMORY','PREEMPTED','BOOT_FAIL','DEADLINE','REVOKED'}
        if job[1].split()[0].split('+')[0] in terminal:
            identity.update(state='GPU_explicit_terminal_inspect_original_handle_no_restart');receipt.write_text(json.dumps(identity,indent=2)+'\n');return
        ready=False
        try:
            point=read(directory/f'validation_{args.step:05d}.json')
            lines=(directory/'validation_curve.jsonl').read_text().splitlines()
            curve=[json.loads(v) for v in lines if v]
            measured=next(v for v in curve if v['step']==args.step)
            ready=all(measured[k]==point[k] for k in measured if k.startswith('mean_')) and (directory/f'step_{args.step:05d}_locked.pt').exists()
        except (FileNotFoundError,json.JSONDecodeError,StopIteration):pass
        if ready and job[1] in ['RUNNING','COMPLETED']:
            target=HERE/'evidence'/f'snapshot{args.step:05d}_submission.json';assert not target.exists()
            job_id=subprocess.check_output(['sbatch','--parsable','--export=ALL,V32_SNAPSHOT_STEP='+str(args.step),str(HERE/'snapshot.sbatch')],text=True).strip().split(';')[0]
            assert job_id.isdigit()
            with target.open('x') as f:json.dump(dict(CPU_job=job_id,source_GPU=plan['full_GPU'],actual_saved_step=args.step,new_GPU_jobs=0,new_rollouts=0),f,indent=2);f.write('\n')
            identity.update(state='completed_after_actual_saved_milestone_CPU_submitted',CPU_snapshot=job_id)
            receipt.write_text(json.dumps(identity,indent=2)+'\n');print(json.dumps(identity),flush=True);return
        state_path=directory/'status.json'
        if state_path.exists():
            try:identity['last_saved_training_updates']=read(state_path)['updates_completed']
            except (FileNotFoundError,json.JSONDecodeError):pass
        receipt.write_text(json.dumps(identity,indent=2)+'\n')
        print(json.dumps({k:identity.get(k) for k in ['source_GPU','target_step','last_saved_training_updates','last_checked_UTC']}),flush=True)
        time.sleep(30)
    identity.update(state='observation_deadline_reached_not_GPU_terminal');receipt.write_text(json.dumps(identity,indent=2)+'\n');print(json.dumps(identity),flush=True)


if __name__=='__main__':main()
