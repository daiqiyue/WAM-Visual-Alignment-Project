import json
import os
import subprocess
from .common import HERE,BASE,SETTINGS,read,plan_gate,completed


def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['SLURM_JOB_ID']
    plan=plan_gate();proof=read(HERE/'evidence/CPU_preflight.json')
    assert proof['passed'] and proof['plan_sha256']==plan['identity_sha256'];completed(proof['CPU_job'])
    full=read(BASE/'evidence/full_submission.json');assert full['plan_sha256']==plan['training_plan_sha256']
    jobs={}
    for setting in SETTINGS:
        jobs[setting]=subprocess.check_output(['sbatch','--parsable','--dependency=afterok:'+full['CPU_admission'],str(HERE/'dispatch.sbatch'),setting],text=True).strip().split(';')[0]
    with (HERE/'evidence/pipeline_connection.json').open('x') as f:json.dump(dict(state='connected_not_run',CPU_connect=os.environ['SLURM_JOB_ID'],
        CPU_full_admission=full['CPU_admission'],CPU_dispatches=jobs,plan_sha256=plan['identity_sha256'],new_success_rate=None),f,indent=2)
    print('Fixed142 dependencies connected',jobs,flush=True)


if __name__=='__main__':main()
