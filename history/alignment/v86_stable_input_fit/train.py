"""Fixed512 updates, all raw points, no OOD feedback or automatic expansion."""
from argparse import ArgumentParser
import json,os,time,traceback,fcntl
from pathlib import Path
import numpy as np
import torch
from v33.common import allocation,write,sha,now
from v6.data import Windows
from v67_arps.utils import fingerprint,snapshot
from v84_head_fit.core import action_loss
from v84_head_fit.update import evaluate,coverage
from v84_head_fit.checkpoint import save,load
from .core import BASE,ASSETS,plan,build,named_digest


def update(rt,opt,item,step,fixed):
    began=time.perf_counter();rt.train_mode();opt.zero_grad(set_to_none=True)
    features,mapping=rt.action_conditioning_pass(item['current'],100000+step)
    assert not mapping['GT_future_in_condition']
    torch.manual_seed(500000+step);torch.cuda.manual_seed_all(500000+step)
    loss=action_loss(rt,features,item,'learned32');assert torch.isfinite(loss)
    loss.backward();action_value=float(loss.detach());del loss,features
    value=None;video_backward=False
    if bool(item['future_valid'].all()):
        video=rt.video_training_pass(item['current'],item['future_rgb'],110000+step)
        assert torch.isfinite(video);value=float(video.detach())
        if video.requires_grad:video.backward();video_backward=True
        else:assert fixed,'Joint video objective unexpectedly lacks gradients'
        del video
    active=[q for q in rt.model.parameters() if q.requires_grad]
    assert all(q.dtype==torch.float32 for q in active)
    norm=torch.nn.utils.clip_grad_norm_(active,1.);assert torch.isfinite(norm)
    opt.step();torch.cuda.synchronize()
    return dict(step=step+1,sample=item['key'],episode_index=item['episode_index'],task_index=item['task_index'],
                action_loss=action_value,video_loss=value,video_objective_backpropagated=video_backward,
                fixed_nonhead=fixed,grad_norm=float(norm),seconds=time.perf_counter()-began,
                condition_input_contains_real_future=False,peak_allocated_bytes=torch.cuda.max_memory_allocated())


def main():
    parser=ArgumentParser();parser.add_argument('--condition',required=True);args=parser.parse_args()
    allocation();torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    p=plan();assert args.condition in p['conditions']
    pre=json.loads((BASE/'CPU_preflight.json').read_text());assert pre['plan_sha256']==p['identity_sha256']
    out=ASSETS/args.condition/('GPU_'+os.environ['SLURM_JOB_ID']);assert not out.exists();out.mkdir(parents=True)
    local=BASE/'outputs'/(args.condition+'_'+os.environ['SLURM_JOB_ID']);local.mkdir(parents=True);snapshot(local,p)
    rt,opt,nonhead=build(local,args.condition,p)
    head0=fingerprint(rt.model.action_model.native);nonhead0=named_digest(nonhead)
    fixed=args.condition!='joint_reference';train,val=Windows('train'),Windows('validation');rows=[];offline=[]
    initial_trainables=fingerprint(rt.model);start=time.perf_counter()
    for step in range(p['updates']+1):
        if step in p['offline_checkpoints']:
            record=dict(step=step,train=evaluate(rt,train,p['train_indices'],'learned32'),
                        validation=evaluate(rt,val,p['validation_indices'],'learned32'))
            write(out/f'offline_{step:05d}.json',record);offline.append(record)
            if step==0 and args.condition!='fixed_nonhead_random':
                reference=json.loads(Path(p['qualification_original_result']).read_text())['validation_before']
                assert record['train']['samples']==reference['train']['samples']
                assert record['validation']['samples']==reference['validation']['samples']
        if step==p['updates']:break
        index=p['train_indices'][step%len(p['train_indices'])];item=train.get(index)
        assert item['key']==p['train_samples'][str(index)]['key']
        if fixed:assert not any(q.requires_grad for q in nonhead.values())
        row=update(rt,opt,item,step,fixed);rows.append(row)
        with (out/'updates.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        if (step+1)%16==0:
            write(local/'status.json',dict(status='running',condition=args.condition,retained_updates=step+1,GPU_job=os.environ['SLURM_JOB_ID']))
            print(args.condition,'actual update',step+1,flush=True)
    assert head0!=fingerprint(rt.model.action_model.native)
    nonhead_final=named_digest(nonhead)
    if fixed:assert nonhead_final==nonhead0,'Frozen nonhead parameters changed'
    else:assert nonhead_final!=nonhead0
    # Serialize this experiment's writers to guard the shared400GB cap. No old
    # checkpoint/result is removed, replaced or compressed with lost precision.
    from v34 import safe_storage
    safe_storage.BASE=BASE
    with (BASE/'checkpoint_storage.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        upper=12*sum(q.numel() for q in rt.model.parameters() if q.requires_grad)+64_000_000
        capacity=safe_storage.storage_check(upper)
        checkpoint=save(out/'checkpoint_00512.pt',rt,opt,p['updates'],coverage(rows),p,include_optimizer=True)
    state=load(checkpoint['path'],rt,p,opt);assert state['step']==p['updates'];del state
    current=val.get(p['validation_indices'][0])['current']
    a=rt.predict_action(current,901);state=load(checkpoint['path'],rt,p,opt=None);del state
    b=rt.predict_action(current,901);assert np.array_equal(a,b) and a.shape==(8,7) and np.isfinite(a).all()
    result=dict(status='completed',utc=now(),GPU_job=os.environ['SLURM_JOB_ID'],GPU_name=torch.cuda.get_device_name(),
                plan_sha256=p['identity_sha256'],condition=args.condition,retained_updates=p['updates'],
                checkpoint=checkpoint,initial_trainables_sha256=initial_trainables,initial_head_sha256=head0,
                final_head_sha256=fingerprint(rt.model.action_model.native),initial_nonhead_sha256=nonhead0,
                final_nonhead_sha256=nonhead_final,fixed_nonhead=fixed,frozen_nonhead_unchanged=(nonhead0==nonhead_final),
                actual_optimizer_groups=rt.initialization['actual_optimizer_groups'],coverage=coverage(rows),
                offline_measurements=offline,checkpoint_optimizer_loaded=True,checkpoint_actions_repeat_exact=True,
                new_rollouts=0,alignment_loss_applied=False,large_training_automatically_started=False,
                elapsed_seconds=time.perf_counter()-start,peak_allocated_bytes=torch.cuda.max_memory_allocated(),capacity=capacity)
    write(out/'completed.json',result);write(local/'status.json',dict(status='completed',condition=args.condition,retained_updates=p['updates']))
    write(BASE/(args.condition+'_GPU_completed.json'),dict(status='completed',results=str(out),source_sha256=sha(out/'completed.json'),plan_sha256=p['identity_sha256']))

if __name__=='__main__':
    try:main()
    except Exception:
        write(BASE/('failed_'+os.environ.get('SLURM_JOB_ID','unknown')+'.json'),dict(status='failed',utc=now(),GPU_job=os.environ.get('SLURM_JOB_ID'),traceback=traceback.format_exc()));raise
