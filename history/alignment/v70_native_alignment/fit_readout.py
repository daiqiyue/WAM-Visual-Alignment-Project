"""Clean-only ridge readout and gradients; frozen policy, zero policy updates."""
import json,os,time,traceback,hashlib
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from v33.common import ROOT,SHARED,allocation,digest,sha,write,now
from v7.runtime import WarmRuntime
from v6.data import Windows
from v6.readout import tensor_digest
from v67_arps.teacher import Teacher,precision
from .spatial import NativeTeacherProjector

BASE=ROOT/'alignment/v70_native_alignment'
ASSETS=SHARED/'assets/cosmos_visual_alignment/v70_native_alignment'


def targets(teacher,item,data):
    current,future,valid,meta=teacher.targets(item,data)
    target=torch.cat([current[:,None],future[:,:1]],dim=1)
    eligible=torch.stack([torch.ones_like(valid[:,0]),valid[:,0]],dim=1)
    return target,eligible,meta


def metrics(pred,target,eligible):
    out={}
    for t,label in enumerate(['current','near_future']):
        if not bool(eligible[:,t].all()):
            out[label]=None;continue
        out[label]={}
        for c,view in enumerate(['external','wrist']):
            p,y=pred[:,t,c].float(),target[:,t,c].float()
            values=dict(MSE=float((p-y).square().mean()),cosine=float(F.cosine_similarity(p,y,dim=-1).mean()))
            if t:
                values.update(repeat_current_teacher_MSE=float((target[:,0,c]-y).square().mean()),
                    repeat_current_teacher_cosine=float(F.cosine_similarity(target[:,0,c],y,dim=-1).mean()),
                    repeat_predicted_current_MSE=float((pred[:,0,c]-y).square().mean()),
                    zero_delta_MSE=float((y-target[:,0,c]).square().mean()),
                    predicted_delta_MSE=float(((p-pred[:,0,c])-(y-target[:,0,c])).square().mean()))
            out[label][view]=values
    return out


def gradient_probe(runtime,projector,teacher,train):
    item=next(train.get(i) for i in range(20) if train.get(i)['future_valid'].all())
    target,eligible,_=targets(teacher,item,train);assert bool(eligible[0,1])
    for n,p in runtime.e.transformer.named_parameters():p.requires_grad_('lora_A' in n or 'lora_B' in n)
    runtime.model.action_model.bridge.requires_grad_(True)
    runtime.e.transformer.train();runtime.model.action_model.train()
    features,_=runtime.action_conditioning_pass(item['current'],670001)
    memories=runtime.memories(features,item['current'])
    with torch.autocast('cuda',dtype=torch.bfloat16):prediction=projector(memories[0])
    loss=F.smooth_l1_loss(prediction[:,1].float(),target[:,1].float())+(1-F.cosine_similarity(prediction[:,1].float(),target[:,1].float(),dim=-1)).mean()
    action=runtime.action_loss(memories,item)
    a=torch.autograd.grad(action,memories[0],retain_graph=True)[0]
    g=torch.autograd.grad(loss,memories[0],retain_graph=True)[0]
    video=[p for p in runtime.e.transformer.parameters() if p.requires_grad]
    grads=torch.autograd.grad(loss,video,allow_unused=True)
    norm=sum(float(x.float().square().sum()) for x in grads if x is not None)**.5
    assert float(a.float().norm())>0 and float(g.float().norm())>0 and norm>0
    result=dict(passed=True,sample=item['key'],action_gradient_to_actual_first_memory=float(a.float().norm()),
        future_alignment_gradient_to_same_memory=float(g.float().norm()),future_alignment_gradient_to_video_LoRA=norm,
        future_memory_gradient_RMS=float(g[:,392:].float().square().mean().sqrt()),
        real_future_only_loss_target=True,optimizer_updates=0)
    runtime.model.eval().requires_grad_(False)
    return result


def main():
    allocation();torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    p=json.loads((BASE/'readout_plan.json').read_text())
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    for f,h in p['sources'].items():assert sha(ROOT/f)==h,f
    recovery=json.loads((ROOT/'alignment/v69_native_regression/completion.json').read_text())
    assert recovery['status']=='completed' and recovery['native_restored_successes']==20
    from v34 import safe_storage
    safe_storage.BASE=BASE;safe_storage.storage_check(100000000)
    out=BASE/'ridge_readout_attempt0';assert not out.exists();out.mkdir()
    write(out/'status.json',dict(status='running',job_id=os.environ['SLURM_JOB_ID'],phase='loading',policy_updates=0))
    torch.manual_seed(0);torch.cuda.manual_seed_all(0);np.random.seed(0)
    runtime=WarmRuntime(out,'warm_baseline',0,inference=True);runtime.model.eval().requires_grad_(False)
    assert runtime.teacher is None
    for m in runtime.model.action_model.bridge.adapters:
        assert not bool(m[-1].weight.count_nonzero()) and not bool(m[-1].bias.count_nonzero())
    train,val=Windows('train'),Windows('validation')
    checks=[train.get(0)['current'],val.get(0)['current']]
    physical_before=[runtime.predict_action(c,81) for c in checks]
    actor_before=tensor_digest(runtime.model.action_model)
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(70000);torch.cuda.manual_seed_all(70000)
        projector=NativeTeacherProjector().cuda().eval().requires_grad_(False)
    teacher=Teacher();assert teacher.processor.size['shortest_edge']==292 and teacher.processor.crop_size=={'height':256,'width':256}
    width=2049;xx=torch.zeros(width,width,dtype=torch.float64,device='cuda');xy=torch.zeros(width,1024,dtype=torch.float64,device='cuda')
    points=0;train_keys=[];started=time.monotonic()
    for index in p['fit_indices']:
        item=train.get(index)
        with torch.no_grad():
            features,_=runtime.action_conditioning_pass(item['current'],710000+index)
            inputs=projector.inputs(features[17]);target,eligible,_=targets(teacher,item,train)
            mask=eligible[:,:,None,None].expand(target.shape[:-1]);x=inputs[mask];y=target[mask]
            assert torch.isfinite(x).all() and torch.isfinite(y).all()
            x=torch.cat([x,torch.ones(x.shape[0],1,device='cuda')],dim=1)
            with precision():xx.add_((x.T@x).double());xy.add_((x.T@y).double())
        points+=len(x);train_keys.append(item['key'])
        if (index+1)%32==0:
            write(out/'status.json',dict(status='running',phase='ridge_statistics',fit_windows=index+1,fit_patch_pairs=points,policy_updates=0));print('fit_windows',index+1,flush=True)
    assert len(train.episodes_used)==308 and len(set(train_keys))==512
    regularizer=float(xx.diag().mean())*p['ridge_trace_fraction']
    solution=torch.linalg.solve(xx.cpu()+torch.eye(width,dtype=torch.float64)*regularizer,xy.cpu()).float()
    with torch.no_grad():projector.linear.weight.copy_(solution[:-1].T.cuda());projector.linear.bias.copy_(solution[-1].cuda())
    del xx,xy,solution
    ASSETS.mkdir(parents=True,exist_ok=True);destination=ASSETS/'teacher_readout_ridge.pt'
    assert not destination.exists()
    torch.save(dict(state_dict={k:v.detach().cpu() for k,v in projector.state_dict().items()},plan_sha256=p['identity_sha256'],
        C0=runtime.c0['identity_sha256'],fit_windows=512,fit_episodes=sorted(train.episodes_used),fit_patch_pairs=points,
        target='standardizedVJEPA2current_and_mean[2,4,6,8]causalclipfields',loss_only=True),destination)
    rows=[]
    for index in p['validation_indices']:
        item=val.get(index)
        with torch.no_grad():
            features,_=runtime.action_conditioning_pass(item['current'],720000+index)
            prediction=projector(features[17]);target,eligible,meta=targets(teacher,item,val)
        rows.append(dict(index=index,sample=item['key'],task_index=item['task_index'],metrics=metrics(prediction,target,eligible)))
        if (index+1)%20==0:print('validation_windows',index+1,flush=True)
    gradient=gradient_probe(runtime,projector,teacher,train)
    assert tensor_digest(runtime.model.action_model)==actor_before
    assert all(np.array_equal(a,runtime.predict_action(c,81)) for a,c in zip(physical_before,checks))
    write(BASE/'readout_completed.json',dict(status='completed',utc=now(),GPU_job=os.environ['SLURM_JOB_ID'],
        readout=str(destination),readout_sha256=sha(destination),fit_windows=len(train_keys),fit_unique_windows=len(set(train_keys)),
        fit_episode_count=len(train.episodes_used),fit_patch_pairs=points,ridge_regularizer=regularizer,
        validation_windows=len(rows),validation_episode_count=len({r['sample'].split(':')[0] for r in rows}),validation=rows,
        gradient_probe=gradient,teacher_cost=teacher.cost(),policy_actions_before_after_exact=True,all_action_weights_unchanged=True,
        policy_optimizer_updates=0,readout_fits=1,new_rollouts=0,elapsed_seconds=time.monotonic()-started,
        scope='loss-only teacher readout fitted on clean training; frozen policy, not an alignment/control result',
        far_teacher_targets='encoded for existing interface compatibility but unused in this near-horizon readout'))
    write(out/'status.json',dict(status='completed',policy_updates=0,readout_fits=1,validation_windows=142));print('Frozen policy and ridge teacher readout/actual memory gradients verified',flush=True)


if __name__=='__main__':
    try:main()
    except Exception:
        write(BASE/'readout_failed.json',dict(status='failed',traceback=traceback.format_exc(),policy_updates=0));raise
