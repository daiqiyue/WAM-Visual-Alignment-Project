"""Independent CPU verification of the actual new qualification, no GPU model."""
from argparse import ArgumentParser
import json
import os
import subprocess
import torch
from v6.checkpoint import source_identity
from v34.verify_training import same_values
from .common import BASE,plan,now,sha,write
from .train import location

def main():
    parser=ArgumentParser();parser.add_argument('--arm',choices=['control','dinov3'],required=True)
    parser.add_argument('--stage',choices=['smoke16','smallfit512'],required=True);args=parser.parse_args();identity=plan();torch.set_num_threads(1)
    out=location(args.arm,args.stage);status=json.loads((out/'status.json').read_text());assert status['status']=='completed'
    assert status['resume_test']['passed'] and status['inference_test']['exact_repeat'] and status['inference_test']['routing']==list(range(8))*4
    assert json.loads((out/'all_state_restore.json').read_text())['optimizer_RNG_nextupdate_exact']
    assert json.loads((out/'label_free_inference.json').read_text())['teacher_not_called']
    endpoint=json.loads((out/'locked_endpoint.json').read_text());assert sha(endpoint['checkpoint'])==endpoint['sha256']
    a=torch.load(endpoint['checkpoint'],map_location='cpu',weights_only=False);b=torch.load(out/'latest.pt',map_location='cpu',weights_only=False)
    for k in ['parameters','optimizer','rng','coverage','initialization','sources']:assert same_values(a[k],b[k]),k
    target=16 if args.stage=='smoke16' else 512
    assert a['step']==target and a['sources']==source_identity() and len(a['parameters'])==340
    assert all(torch.isfinite(v).all() for v in a['parameters'].values())
    assert a['initialization']['initial_action_and_bridge_sha256']==identity['initial_action_and_bridge_sha256']
    assert a['initialization']['v50_arm']==args.arm and all(g['lr']==1e-5 for g in a['optimizer']['param_groups'])
    rows=[json.loads(s) for s in (out/'updates.jsonl').read_text().splitlines()];assert [r['step'] for r in rows]==list(range(1,target+1))
    diag=rows[0]['diagnostics']
    assert all(diag[k]>0 for k in ['action_H17_gradient_norm','alignment_H17_gradient_norm','weighted_alignment_video_LoRA_gradient_norm'])
    assert diag['teacher_RNG_unchanged'] and diag['teacher_future_loss_only']
    cost=json.loads((out/'teacher_training_cost.json').read_text());assert cost['feature_disk_writes']==0 and cost['RAM_cache_entries']<=64
    if args.arm=='control':assert json.loads((out/'cached_control_prefix_exact.json').read_text())['passed'] and cost['reference_BF16_exact_images']>0
    raw=subprocess.check_output(['sacct','-j',str(status['job_id']),'-n','-P','--format=JobIDRaw,State,ExitCode,ElapsedRaw'],text=True,timeout=45)
    accounting=next(line.split('|') for line in raw.splitlines() if line.split('|')[0]==str(status['job_id']));assert accounting[1:3]==['COMPLETED','0:0']
    result=dict(status='completed',utc=now(),arm=args.arm,stage=args.stage,updates=target,GPU_job=str(status['job_id']),CPU_job=os.environ['SLURM_JOB_ID'],
        allocated_GPU_seconds=int(accounting[3]),plan_sha256=identity['identity_sha256'],checkpoint=endpoint['checkpoint'],checkpoint_sha256=endpoint['sha256'],
        all340_parameters_optimizer_RNG_nextupdate_exact=True,native_sampler_exact_teacher_loss_only=True,alignment_updates_action_read_video_LoRA=True,
        teacher_training_cost=cost,new_rollouts=0,main_training_not_admitted=True)
    write(BASE/f'{args.arm}_{args.stage}_verified.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='teacher_training_cost'}))

if __name__=='__main__':main()
