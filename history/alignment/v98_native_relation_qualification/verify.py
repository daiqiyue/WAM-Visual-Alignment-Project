"""Independent CPU receipt/checkpoint/optimizer/scope checks, not a second GPU replay."""
import json,os,gzip,io
from pathlib import Path
import torch
from v33.common import ROOT,sha,digest,write,now

BASE=Path(__file__).parent


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES');torch.set_num_threads(4)
    p=json.loads((BASE/'plan.json').read_text());assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    for f,h in p['sources'].items():assert sha(ROOT/f)==h,f
    results=[]
    for arm in p['arms']:
        rec=json.loads((BASE/(arm+'_completed.json')).read_text());assert sha(rec['result'])==rec['sha256']
        r=json.loads(Path(rec['result']).read_text())
        assert r['retained_updates']==16 and r['actual_step_calls']==18 and r['new_rollouts']==0
        assert r['plan_sha256']==p['identity_sha256'] and r['arm']==arm
        assert r['optimizer_RNG_parameters_next_update_exact'] and r['teacher_removed_actions_exact'] and r['native8routes_4samplingsteps']
        cp=r['checkpoint'];assert sha(cp['path'])==cp['sha256'] and Path(cp['path']).stat().st_size==cp['bytes']
        with gzip.open(cp['path'],'rb') as f:raw=f.read()
        import hashlib
        assert len(raw)==cp['uncompressed_bytes'] and hashlib.sha256(raw).hexdigest()==cp['uncompressed_sha256']
        x=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=False)
        assert x['step']==16 and x['plan_sha256']==p['identity_sha256'] and x['exact_training_resume_available']
        assert x['coverage']==r['coverage'] and x['coverage']['unique_windows']==16
        assert all(v.dtype==torch.float32 and torch.isfinite(v).all() for v in x['parameters'].values())
        assert x['optimizer']['state'] and all(int(v['step'])==16 for v in x['optimizer']['state'].values())
        assert r['first_update']['diagnostics']['action_to_native_H17']>0
        if arm!='none':assert r['first_update']['diagnostics']['auxiliary_to_video_LoRA']>0
        results.append(r);del x,raw
    assert len({r['common_initial_trainables_sha256'] for r in results})==1
    write(BASE/'completed.json',dict(status='completed_all3_native_relation16_GPU_CPU_verified',utc=now(),CPU_job=os.environ.get('SLURM_JOB_ID'),
        results=results,common_initialization_exact=True,retained_updates=48,actual_step_calls=54,
        checkpoint_FP32_optimizer_RNG_sources_verified=True,new_rollouts=0,main_training_admitted=False,
        scope='True16-update qualification and next-update restore; not convergence, control or OOD benefit.'))
    print('ALL3_NATIVE_RELATION_QUALIFIED',flush=True)


if __name__=='__main__':main()
