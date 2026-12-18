"""CPU proof/byte hashes only; never starts evaluation or further training."""
import gzip
import hashlib
import json
import os
from pathlib import Path

BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for c in iter(lambda:f.read(8<<20),b''):h.update(c)
    return h.hexdigest()


def main():
    p=json.loads((BASE/'plan.json').read_text())
    for f,h in p['sources'].items():assert sha(ROOT/f)==h,f
    rows=[]
    for arm in ['none','current','future']:
        receipt=json.loads((BASE/(arm+'_completed.json')).read_text())
        assert sha(receipt['result'])==receipt['sha256']
        r=json.loads(Path(receipt['result']).read_text())
        assert r['status']=='completed_fixed5000_full_clean_data' and r['updates']==5000
        assert r['plan_sha256']==p['identity_sha256'] and r['coverage']['unique_episodes']==308
        assert r['cold_prefix16']['real_step16_checkpoint_load_into_new_Runtime']
        assert r['new_rollouts']==0 and r['selected_evaluation_step']==5000
        for checkpoint in r['checkpoints']:
            c=checkpoint['receipt'];path=Path(c['path'])
            assert path.stat().st_size==c['bytes'] and sha(path)==c['sha256']
            raw_hash=hashlib.sha256();raw_bytes=0
            with gzip.open(path,'rb') as f:
                for block in iter(lambda:f.read(8<<20),b''):
                    raw_hash.update(block);raw_bytes+=len(block)
            assert raw_hash.hexdigest()==c['uncompressed_sha256'] and raw_bytes==c['uncompressed_bytes']
            assert checkpoint['roundtrip']['passed']
            assert c['exact_training_resume_available']==(checkpoint['step']==5000)
        rows.append(r)
    assert len({r['common_initial_trainables_sha256'] for r in rows})==1
    out=dict(status='completed_all3_fixed5000_GPU_CPU_verified',CPU_job=os.environ.get('SLURM_JOB_ID'),
        plan_sha256=p['identity_sha256'],results=rows,total_retained_updates=15000,
        new_rollouts=0,control_or_OOD_success='unmeasured',next='Separate fixed5000 deployment and development evaluation; no automatic further training')
    (BASE/'completed.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out['status'],flush=True)


if __name__=='__main__':main()
