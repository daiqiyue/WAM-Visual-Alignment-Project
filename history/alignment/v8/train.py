"""Matched augmentation-only vs action-memory consistency, independent C0 starts."""
from argparse import Namespace
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import torch
from v6 import train as core
from v6.checkpoint import rng,restore_rng
from v7.train import checked_runtime,optimizer
from .augmentation import augment_current
from .consistency import memory_consistency

BASE=Path(__file__).resolve().parent
MODES=['augmentation_only','memory_consistency']

def runtime_factory(out,mode,seed):
    runtime=checked_runtime(out,'warm_baseline',seed)
    runtime.mode=mode
    runtime.initialization.update(mode=mode,v8_sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [BASE/'train.py',BASE/'augmentation.py',BASE/'consistency.py']},
        consistency_target='stop_gradient_clean_student_memory; not frozen teacher',
        train_action_objective='half clean FM plus half augmented FM; same action noise')
    core.write(Path(out)/'initialization.json',runtime.initialization)
    return runtime

def set_action_noise(noise):
    torch.manual_seed(500000+noise);torch.cuda.manual_seed_all(500000+noise)

def update(runtime,data,item,index,optimizer,weight=.1,diagnostic=False):
    started=time.perf_counter();torch.cuda.reset_peak_memory_stats();runtime.train_mode()
    optimizer.zero_grad(set_to_none=True)
    noise=index+runtime.seed*1000000
    augmented,augmeta=augment_current(item['current'],1200000+noise)
    features,mapping=runtime.action_conditioning_pass(item['current'],100000+noise)
    memories=runtime.memories(features,item['current'])
    target=[m.detach() for m in memories]
    set_action_noise(noise);clean=runtime.action_loss(memories,item)
    (.5*clean).backward()
    del features,memories
    features,augmapping=runtime.action_conditioning_pass(augmented,100000+noise)
    memories=runtime.memories(features,augmented)
    set_action_noise(noise);augaction=runtime.action_loss(memories,item)
    consistency=memory_consistency(memories,target)
    effective=weight if runtime.mode=='memory_consistency' else 0.
    total=.5*augaction+effective*consistency
    assert torch.isfinite(total) and torch.isfinite(clean)
    checks=None
    if diagnostic:
        assert mapping==augmapping
        grad=torch.autograd.grad(consistency,features[17],retain_graph=True)[0]
        actiongrad=torch.autograd.grad(augaction,features[17],retain_graph=True)[0]
        assert grad.norm()>0 and actiongrad.norm()>0
        assert all(not x.requires_grad for x in target)
        head=next(p for p in runtime.model.action_model.native.parameters() if p.requires_grad)
        assert torch.autograd.grad(consistency,head,allow_unused=True,retain_graph=True)[0] is None
        p=runtime.prepare_current(item['current'],100000+noise,1)
        q=runtime.prepare_current(augmented,100000+noise,1)
        assert torch.equal(p['z'][:,:,1:],q['z'][:,:,1:])
        checks=dict(routing=list(runtime.model.action_model.routing_trace),mapping=mapping,
            teacher_input='current RGB only; clean student branch stop-gradient',
            future_initial_noise_exact=True,target_detached=True,
            consistency_gradient_actual_H17=float(grad.float().norm()),
            action_gradient_actual_H17=float(actiongrad.float().norm()),
            consistency_has_no_direct_native_action_head_gradient=True,
            weighted_consistency_to_action_gradient_ratio=float(effective*grad.float().norm()/(.5*actiongrad.float().norm())),
            augmentation=augmeta)
        del p,q,grad,actiongrad
    total.backward()
    del features,memories,target,total
    video_value=None
    if bool(item['future_valid'].all()):
        video=runtime.video_training_pass(item['current'],item['future_rgb'],110000+noise)
        assert torch.isfinite(video);video.backward();video_value=float(video.detach())
    trainable=[p for p in runtime.model.parameters() if p.requires_grad]
    norm=torch.nn.utils.clip_grad_norm_(trainable,1)
    assert torch.isfinite(norm)
    if diagnostic:
        checks['gradient_all_trainable']=float(norm)
        assert norm>0
    optimizer.step();torch.cuda.synchronize()
    return dict(step=index+1,sample=item['key'],task_index=item['task_index'],episode_index=item['episode_index'],
        action_loss=float((clean.detach()+augaction.detach())*.5),clean_action_loss=float(clean.detach()),
        augmented_action_loss=float(augaction.detach()),alignment_loss=float(consistency.detach()),
        video_loss=video_value,alignment_weight=effective,grad_norm=float(norm),
        seconds=time.perf_counter()-started,peak_allocated_bytes=torch.cuda.max_memory_allocated(),diagnostics=checks)

@torch.no_grad()
def validate(runtime,data,indices):
    before=rng();runtime.model.eval();rows=[]
    for i in indices:
        item=data.get(i)
        features,_=runtime.action_conditioning_pass(item['current'],900+i)
        memories=runtime.memories(features,item['current'])
        torch.manual_seed(900+i);torch.cuda.manual_seed_all(900+i)
        clean=float(runtime.action_loss(memories,item));target=[m.detach() for m in memories]
        augmented,_=augment_current(item['current'],1900000+i)
        features,_=runtime.action_conditioning_pass(augmented,900+i)
        memories=runtime.memories(features,augmented)
        torch.manual_seed(900+i);torch.cuda.manual_seed_all(900+i)
        rows.append(dict(sample=item['key'],task_index=item['task_index'],action_loss=clean,
            augmented_action_loss=float(runtime.action_loss(memories,item)),
            alignment_loss=float(memory_consistency(memories,target))))
    restore_rng(before)
    return dict(mean_action_loss=float(np.mean([r['action_loss'] for r in rows])),
        mean_augmented_action_loss=float(np.mean([r['augmented_action_loss'] for r in rows])),
        mean_alignment_loss=float(np.mean([r['alignment_loss'] for r in rows])),
        windows=len(rows),episodes=len({r['sample'].split(':')[0] for r in rows}),samples=rows)

def main():
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    plan=json.loads((BASE/'evidence/smoke_plan.json').read_text())
    for name,digest in plan['sources'].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest
    core.BASE=BASE;core.Runtime=runtime_factory;core.optimizer_for=optimizer
    core.update=update;core.validate=validate
    original_write=core.write
    def accurate_write(path,value):
        if path.name=='protocol.json':
            value.update(head_lr=1e-5,video_or_method_lr=1e-5,
                action_scope='frozen C0 base plus rank8 LoRA and residual multi-depth bridge',
                action_training='half clean plus half augmented FM; original clean video FM',
                alignment_target='clean student memory stop-gradient; no DINO/Theia/future teacher',
                identity_sha256=plan['identity_sha256'])
        original_write(path,value)
    core.write=accurate_write
    for mode in MODES:
        core.run(Namespace(label='smoke64_attempt0',seed=0,updates=64,resume=None,
                           small_fit=False,weight=.1),mode)

if __name__=='__main__':main()
