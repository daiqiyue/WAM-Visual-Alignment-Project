"""Verified, job-private node-local copy of C0; project weights stay read-only."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

ROOT=Path(__file__).resolve().parents[2]


def stage_robot():
    job=os.environ['SLURM_JOB_ID'];assert job.isdigit()
    c0=json.loads((ROOT/'alignment/configs/C0.json').read_text())
    destination=Path('/tmp')/f'dml_{os.getuid()}_cosmos_{job}'/'robot'
    destination.mkdir(parents=True,exist_ok=True,mode=0o700)
    proof_path=destination/'verified_C0.json';start=time.perf_counter()
    if proof_path.exists():
        proof=json.loads(proof_path.read_text());assert proof['C0']==c0['identity_sha256']
        assert all(Path(x['destination']).stat().st_size==x['bytes'] and Path(x['destination']).stat().st_mtime_ns==x['mtime_ns'] for x in proof['files'])
    else:
        assert shutil.disk_usage(destination).free>35_000_000_000,'Insufficient node-local staging disk'
        original=ROOT/'phase1/assets/mondo-robotics/dit4dit-model/dit4dit_libero'
        proof={'C0':c0['identity_sha256'],'job_id':job,'files':[]}
        for asset in c0['robot_assets']:
            source=Path(asset['local_path']);target=destination/source.relative_to(original)
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(source,target)
            digest=hashlib.sha256()
            with target.open('rb') as f:
                for block in iter(lambda:f.read(8*1024*1024),b''):digest.update(block)
            assert digest.hexdigest()==asset['actual_sha256'] and target.stat().st_size==asset['actual_bytes']
            target.chmod(0o400)
            proof['files'].append({'destination':str(target),'sha256':digest.hexdigest(),'bytes':target.stat().st_size,'mtime_ns':target.stat().st_mtime_ns})
        proof_path.write_text(json.dumps(proof,indent=2)+'\n')
    os.environ['DIT4DIT_ROBOT_DIR']=str(destination)
    report={**proof,'setup_seconds':time.perf_counter()-start,'temporary_copy_only':True}
    (ROOT/'alignment/evidence'/f'model-stage-{job}.json').write_text(json.dumps(report,indent=2)+'\n')
    with (ROOT/'alignment/evidence'/f'model-stage-{job}.jsonl').open('a') as f:f.write(json.dumps(report)+'\n')
    print('Verified node-local C0:',destination,'setup_seconds',report['setup_seconds'],flush=True)
    return report
