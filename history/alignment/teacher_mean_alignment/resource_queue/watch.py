"""Reuse the prior queue observer, scoped to three already submitted jobs.

Only change an owned pending job's partition/QOS when a current authorized
COE submit slot is available. Never submit, cancel, restart or requeue a GPU.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/'alignment/teacher_mean_alignment'
HERE=Path(__file__).resolve().parent
JOBS={j:'TRAIN_GPU.sbatch' for j in ('7296283','7296337','7296340')}
OLD=ROOT/'alignment/policy_reference_alignment/queue_watch.py'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checked_job(original_fields,job):
    assert job in JOBS
    value=original_fields(job)
    if value is not None:
        assert value['UserId'].split('(')[0]=='researcher' and value['Account']=='ece'
        assert value['WorkDir']==str(ROOT) and value['Command']==str(BASE/'TRAIN_GPU.sbatch')
        assert value['TimeLimit']=='06:00:00'
        requested=dict(part.split('=',1) for part in value['ReqTRES'].split(','))
        assert requested['gres/gpu']==requested['gres/gpu:h100']=='1'
    return value


def main(inspect_only):
    from policy_reference_alignment import queue_watch as original
    original_fields=original.fields
    if inspect_only:
        assert not (HERE/'inspection.json').exists()
        observations={j:checked_job(original_fields,j) for j in JOBS}
        permissions=subprocess.check_output(['sacctmgr','-n','-P','show','assoc','where',
            'user=researcher','account=ece','format=Account,QOS'],text=True)
        assert 'coe-ice' in permissions and 'coc-ice' in permissions
        count_raw=subprocess.check_output(['squeue','-u','researcher','-h','-o','%q'],text=True)
        record=dict(status='completed_read_only_scope_inspection',jobs=observations,
            current_COE_jobs=sum(x.strip()=='coe-ice' for x in count_raw.splitlines()),
            permissions=permissions,GPU_jobs_changed=0,source_sha256=sha(__file__),reused_source_sha256=sha(OLD),
            policy='Prior proven5h observer,30s intervals; only these three IDs, pending jobs only, normal50-slot QOS limit; no GPU restart or resubmission. Model sources unchanged.')
        (HERE/'inspection.json').write_text(json.dumps(record,indent=2)+'\n')
        print('ACTUAL_SCOPE_INSPECTION_PASSED',list(JOBS),record['current_COE_jobs'],flush=True)
        return
    assert os.environ['SLURM_JOB_ID'].isdecimal() and not os.environ.get('CUDA_VISIBLE_DEVICES')
    record=json.loads((HERE/'inspection.json').read_text())
    assert record['source_sha256']==sha(__file__) and record['reused_source_sha256']==sha(OLD)
    original.BASE=BASE;original.JOBS=JOBS
    original.fields=lambda job:checked_job(original_fields,job)
    original.main()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--inspect-only',action='store_true')
    main(parser.parse_args().inspect_only)
