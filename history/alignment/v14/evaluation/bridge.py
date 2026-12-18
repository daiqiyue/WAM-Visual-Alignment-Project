"""Queue endpoint selection only after all actual training-summary evidence."""
import json
import os
import re
import subprocess
from .common import BASE,HERE,protocol


def main():
    assert os.environ.get('SLURM_JOB_ID') and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    parent=protocol();full=json.loads((BASE/'training_jobs/full_jobs.json').read_text());job=full['CPU_summary_job'];assert job.isdigit()
    target=HERE/'bridge_job.json';assert not target.exists()
    output=subprocess.check_output(['sbatch','--parsable','--dependency=afterok:'+job,str(HERE/'submit.sbatch')],text=True).strip();new=output.split(';')[0];assert re.fullmatch('[0-9]+',new)
    result=dict(job_id=new,dependency='afterok:'+job,state='submitted_not_completed',GPU_requested=False,protocol_sha256=parent['identity_sha256'])
    target.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
