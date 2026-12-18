"""Separate head and non-head updates on the same locked clean window bank."""
import json,os,traceback
from pathlib import Path
import torch
from v33.common import ROOT,SHARED,allocation,write,sha,digest,now
from v6.data import Windows
from v84_head_fit.core import build,plan as training_plan
from v84_head_fit.checkpoint import load
from v84_head_fit.update import evaluate
from v67_arps.utils import fingerprint

BASE=ROOT/'alignment/v85_component_drift'
ASSETS=SHARED/'assets/cosmos_visual_alignment/v85_component_drift'


def main():
    allocation();torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    p=json.loads((BASE/'plan.json').read_text());assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    for f,h in p['sources'].items():assert sha(ROOT/f)==h,f
    tp=training_plan();assert tp['identity_sha256']==p['training_plan_sha256']
    gate=json.loads((ROOT/'alignment/v84_head_fit/qualification_completed.json').read_text())
    assert gate['status']=='completed_GPU_CPU_verified' and gate['fresh_Runtime_nonzero_optimizer_replay_exact']
    assert sha(gate['checkpoint']['path'])==gate['checkpoint']['sha256']==p['checkpoint_sha256']
    from v34 import safe_storage
    safe_storage.BASE=BASE;capacity=safe_storage.storage_check(2_000_000)
    out=ASSETS/('GPU_'+os.environ['SLURM_JOB_ID']);assert not out.exists();out.mkdir(parents=True)
    rt,opt=build(BASE/('runtime_'+os.environ['SLURM_JOB_ID']),'learned32','reference_full',tp)
    assert rt.teacher is None
    own={n:q for n,q in rt.model.named_parameters() if q.requires_grad}
    initial={n:q.detach().cpu().clone() for n,q in own.items()}
    stored=load(p['checkpoint'],rt,tp,opt=None);trained=stored['parameters'];del stored['optimizer']
    assert set(initial)==set(trained)==set(own)
    reference=json.loads((Path(gate['results'])/'completed.json').read_text())
    train,val=Windows('train'),Windows('validation');rows=[]
    for condition in p['conditions']:
        use_head=condition in ('trained_head_only','trained_all')
        use_nonhead=condition in ('trained_nonhead_only','trained_all')
        with torch.no_grad():
            for name,param in own.items():
                is_head=name.startswith('action_model.native.')
                donor=trained if (use_head if is_head else use_nonhead) else initial
                param.copy_(donor[name])
        result=dict(condition=condition,head_donor_step=16 if use_head else 0,
                    nonhead_donor_step=16 if use_nonhead else 0,
                    train=evaluate(rt,train,tp['train_indices'],'learned32'),
                    validation=evaluate(rt,val,tp['validation_indices'],'learned32'),
                    trainables_sha256=fingerprint(rt.model),optimizer_updates=0,new_rollouts=0)
        if condition in ('initial_all','trained_all'):
            wanted=reference['validation_before' if condition=='initial_all' else 'validation_after']
            for split in ('train','validation'):
                assert result[split]['samples']==wanted[split]['samples'],(condition,split,'endpoint not exactly reproduced')
            result['original_endpoint_all_samples_exact']=True
        write(out/(condition+'.json'),result);rows.append(result)
        print('Completed donor intervention',condition,flush=True)
    write(out/'completed.json',dict(status='completed',utc=now(),GPU_job=os.environ['SLURM_JOB_ID'],GPU_name=torch.cuda.get_device_name(),
          plan_sha256=p['identity_sha256'],training_plan_sha256=tp['identity_sha256'],checkpoint_sha256=p['checkpoint_sha256'],
          conditions=rows,capacity=capacity,optimizer_updates=0,new_rollouts=0,new_trained_policy_created=False,
          limitation='Fixed40 clean offline FM measurements; donor swaps can shift input distribution, not a closed-loop robustness claim'))
    write(BASE/'GPU_completed.json',dict(status='completed',results=str(out),source_sha256=sha(out/'completed.json'),plan_sha256=p['identity_sha256']))

if __name__=='__main__':
    try:main()
    except Exception:
        write(BASE/'failed.json',dict(status='failed',utc=now(),GPU_job=os.environ.get('SLURM_JOB_ID'),traceback=traceback.format_exc()));raise
