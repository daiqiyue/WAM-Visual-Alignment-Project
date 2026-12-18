"""Connect prequalified evaluation to the actual full-training CPU admission."""
import json
import os
import subprocess
from .common import HERE,BASE,EV,read,source_gate


def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['SLURM_JOB_ID']
    training,_,source=source_gate();full=read(BASE/'evidence/full_submission.json')
    assert full['plan_sha256']==training['identity_sha256']
    # This predecessor is new/pending, so controller dependency expiry is irrelevant.
    job=subprocess.check_output(['sbatch','--parsable','--dependency=afterok:'+full['CPU_admission'],str(HERE/'submit.sbatch')],text=True).strip().split(';')[0]
    with (EV/'pipeline_connection.json').open('x') as f:json.dump(dict(state='connected_not_completed',CPU_connect=os.environ['SLURM_JOB_ID'],
        CPU_full_admission=full['CPU_admission'],CPU_evaluation_dispatch=job,training_plan_sha256=training['identity_sha256'],
        evaluation_source_sha256=source['identity_sha256'],new_success_rate=None),f,indent=2)
    print('Evaluation dispatch dependency connected:',job,flush=True)


if __name__=='__main__':main()
