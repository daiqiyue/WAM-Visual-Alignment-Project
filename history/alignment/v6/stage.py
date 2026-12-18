"""Stage C0 on allocated-node disk; write all new records under v6 only."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

def main():
    base=Path(__file__).resolve().parent;root=base.parents[1]
    job=os.environ['SLURM_JOB_ID'];assert job.isdigit()
    destination=Path('/tmp')/f'researcher_cosmos_{job}'/'robot'
    destination.mkdir(parents=True,exist_ok=True,mode=0o700)
    c0=json.loads((root/'alignment/configs/C0.json').read_text())
    proof_path=destination/'verified_C0.json'
    if proof_path.exists():
        assert json.loads(proof_path.read_text())['C0']==c0['identity_sha256']
        return
    assert shutil.disk_usage(destination).free>35_000_000_000
    original=root/'phase1/assets/mondo-robotics/dit4dit-model/dit4dit_libero'
    report=dict(C0=c0['identity_sha256'],job_id=job,files=[]);started=time.monotonic()
    for asset in c0['robot_assets']:
        source=Path(asset['local_path']);target=destination/source.relative_to(original)
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source,target)
        sha=hashlib.sha256()
        with target.open('rb') as stream:
            for chunk in iter(lambda:stream.read(8*1024*1024),b''):sha.update(chunk)
        assert sha.hexdigest()==asset['actual_sha256']
        target.chmod(0o400)
        report['files'].append(dict(path=str(target),bytes=target.stat().st_size,sha256=sha.hexdigest()))
    report['seconds']=time.monotonic()-started
    proof_path.write_text(json.dumps(report,indent=2))
    (base/f'evidence/staging-{job}.json').write_text(json.dumps(report,indent=2))
    print('Verified C0 staged',report['seconds'],flush=True)

if __name__=='__main__':main()
