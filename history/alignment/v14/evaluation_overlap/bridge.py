"""Collect three submitted evaluations; final report still requires full training."""
import json
import os
import re
import subprocess
from .common import BASE, HERE, MODES, protocol, activation


def main():
    assert os.environ.get('SLURM_JOB_ID') and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    plan=protocol();activation();jobs={}
    for mode in MODES:
        record=json.loads((HERE/f'jobs/{mode}.json').read_text());assert record['state']=='submitted_not_completed'
        assert record['protocol_sha256']==plan['identity_sha256'] and record['GPU_job'].isdigit()
        jobs[mode]=record['GPU_job']
    target=HERE/'jobs.json';assert not target.exists()
    training=json.loads((BASE/'training_jobs/full_jobs.json').read_text());summary=training['CPU_summary_job']
    dependency='afterany:'+':'.join(jobs.values())+',afterok:'+summary
    result=dict(state='claiming_final_report',jobs=jobs,protocol_sha256=plan['identity_sha256'],CPU_bridge=os.environ['SLURM_JOB_ID'])
    with target.open('x') as stream:stream.write(json.dumps(result,indent=2)+'\n')
    raw=subprocess.check_output(['sbatch','--parsable','--dependency='+dependency,str(HERE/'report.sbatch')],text=True).strip()
    job=raw.split(';')[0];assert re.fullmatch('[0-9]+',job),raw
    result.update(state='submitted_not_completed',CPU_report=job,dependency=dependency)
    target.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
