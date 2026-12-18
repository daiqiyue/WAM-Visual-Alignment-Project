"""Independent-C0 qualification only; a separate explicit gate is needed for main training."""
from argparse import ArgumentParser,Namespace
from pathlib import Path
import json
import os
import shutil
import torch
from torch.nn import functional as F
from v6 import train as core
from v6.checkpoint import rng,restore_rng
from v6.storage import checkpoint_destination,link_checkpoint
from v7.train import optimizer
from v34.train import update as original_update
from v34 import safe_storage
from v34.verify_training import same_values
from v36.qualify_training import cpu_copy
from .common import ROOT,BASE,plan,sha,write
from .runtime import Runtime

def location(arm,stage):return BASE/'outputs'/f'{arm}_{stage}_attempt0/warm_theia/seed0'

def update(runtime,data,item,index,opt,weight=.1,diagnostic=False):
    # Neither changing teacher nor using a RAM cache may change action/video RNG.
    target_method=runtime.teacher.targets
    def targets(*args,**kwargs):
        before=rng();value=target_method(*args,**kwargs)
        assert same_values(before,rng()) and not value.requires_grad
        return value
    aligned=runtime.alignment_loss;extra={}
    def alignment(features,target,valid):
        loss=aligned(features,target,valid)
        if diagnostic:
            parameters=[p for name,p in runtime.e.transformer.named_parameters() if p.requires_grad and 'lora_' in name]
            grads=torch.autograd.grad(weight*loss,parameters,retain_graph=True,allow_unused=True)
            active=[g.float().square().sum() for g in grads if g is not None]
            assert active,'No alignment gradient reaches the action-read video LoRA'
            value=torch.stack(active).sum().sqrt()
            assert float(value)>0
            extra['weighted_alignment_video_LoRA_gradient_norm']=float(value)
        return loss
    runtime.teacher.targets=targets;runtime.alignment_loss=alignment
    try:row=original_update(runtime,data,item,index,opt,weight,diagnostic)
    finally:runtime.teacher.targets=target_method;runtime.alignment_loss=aligned
    if diagnostic:row['diagnostics'].update(extra,teacher_future_loss_only=True,teacher_RNG_unchanged=True,feature_disk_writes=0)
    return row

@torch.no_grad()
def validate(runtime,data,indices):
    before=rng();runtime.model.eval();rows=[];readouts=[]
    try:
        for index in indices:
            item=data.get(index);features,_=runtime.action_conditioning_pass(item['current'],900+index)
            memories=runtime.memories(features,item['current'])
            torch.manual_seed(900+index);torch.cuda.manual_seed_all(900+index)
            action=runtime.action_loss(memories,item)
            target=runtime.teacher.targets(item,data)
            alignment=runtime.alignment_loss(features,target,item['future_valid'])
            with torch.autocast('cuda',dtype=torch.bfloat16):pred=runtime.model.alignment_projector(features[17])
            mask=pred.new_tensor([1.,float(item['future_valid'][0])]).repeat_interleave(392)[None]
            losses=1-F.cosine_similarity(pred.float(),target.float(),dim=-1)
            assert torch.allclose((losses*mask).sum()/mask.sum(),alignment,atol=1e-6,rtol=1e-6)
            split=losses.reshape(1,2,14,2,14).permute(0,1,3,2,4).reshape(2,2,196).mean(-1)
            repeat=1-F.cosine_similarity(target[:,392:].float(),target[:,:392].float(),dim=-1)
            rows.append(dict(sample=item['key'],task_index=item['task_index'],action_loss=float(action),alignment_loss=float(alignment),
                current_external=float(split[0,0]),current_wrist=float(split[0,1]),
                future_external=float(split[1,0]) if item['future_valid'][0] else None,
                future_wrist=float(split[1,1]) if item['future_valid'][0] else None,
                teacher_repeat_current_future_loss=float(repeat.mean()) if item['future_valid'][0] else None))
            readouts.append((pred.float().cpu(),target.float().cpu(),mask.float().cpu()))
        for i,row in enumerate(rows):
            offset=2 if data.split=='validation' else 1
            j=(i+offset)%len(rows);assert rows[j]['task_index']!=row['task_index']
            pred,_,mask=readouts[i];wrong=readouts[j][1]
            loss=((1-F.cosine_similarity(pred,wrong,dim=-1))*mask).sum()/mask.sum()
            row['wrong_task_alignment_loss']=float(loss);row['correct_over_wrong_task_margin']=float(loss)-row['alignment_loss']
    finally:restore_rng(before)
    return dict(samples=rows,windows=len(rows),episodes=len({r['sample'].split(':')[0] for r in rows}),
        **{'mean_'+key:sum(r[key] for r in rows)/len(rows) for key in ['action_loss','alignment_loss','wrong_task_alignment_loss','correct_over_wrong_task_margin']},
        readout_scope='Correct and fixed next-task labels are loss/readout only; not semantic truth or control benefit. Future RGB+2 represents compressed future group.')

def main():
    parser=ArgumentParser();parser.add_argument('--arm',choices=['control','dinov3'],required=True)
    parser.add_argument('--stage',choices=['smoke16','smallfit512'],required=True);args=parser.parse_args()
    from v33.common import allocation
    allocation();identity=plan();gate=json.loads((BASE/'preflight_completed.json').read_text())
    assert gate['status']=='completed' and gate['plan_sha256']==identity['identity_sha256']
    if args.stage=='smallfit512':
        assert args.arm=='dinov3'
        proof=json.loads((BASE/'dinov3_smoke16_verified.json').read_text());assert proof['status']=='completed'
    target=16 if args.stage=='smoke16' else 512;out=location(args.arm,args.stage);assert not out.exists()
    safe_storage.BASE=BASE;safe_storage.storage_check(1_000_000_000)
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    original_save,original_load,original_write=core.save,core.load,core.write
    core.BASE=BASE;core.optimizer_for=optimizer
    captures=[];reference=[json.loads(s) for s in Path(identity['control_prefix']).read_text().splitlines()];assert len(reference)==16
    def factory(destination,mode,seed):
        assert Path(destination)==out and mode=='warm_theia' and seed==0
        runtime=Runtime(destination,mode,seed,arm=args.arm)
        for relative in identity['sources']:
            p=out/'source_snapshot_complete'/relative;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/relative,p)
        physical=checkpoint_destination(out/'smoke_actions.npy');(out/'smoke_actions.npy').symlink_to(physical)
        predict=runtime.predict_action
        def label_free(current,seed):
            method=runtime.teacher.targets;forward=runtime.teacher.model.forward
            def forbidden(*_args,**_kwargs):raise AssertionError('Loss-only future teacher called in action inference')
            runtime.teacher.targets=forbidden;runtime.teacher.model.forward=forbidden
            try:value=predict(current,seed)
            finally:runtime.teacher.targets=method;runtime.teacher.model.forward=forward
            write(out/'label_free_inference.json',dict(passed=True,teacher_not_called=True))
            return value
        runtime.predict_action=label_free
        return runtime
    def checked_update(runtime,data,item,index,opt,weight=.1,diagnostic=False):
        row=update(runtime,data,item,index,opt,weight,diagnostic)
        fields=['sample','action_loss','alignment_loss','video_loss','grad_norm']
        if args.arm=='control' and args.stage=='smoke16' and index<16:
            assert {k:row[k] for k in fields}=={k:reference[index][k] for k in fields},index
            if index==15:write(out/'cached_control_prefix_exact.json',dict(passed=True,updates=16,source=identity['control_prefix']))
        if index>=target:
            captures.append(dict(row={k:row[k] for k in fields},optimizer=cpu_copy(opt.state_dict()),rng=cpu_copy(rng())))
            if len(captures)==2:
                assert same_values(captures[0],captures[1]);write(out/'all_state_restore.json',dict(passed=True,optimizer_RNG_nextupdate_exact=True,all_parameters_checked_by_core=True))
        return row
    def save(path,runtime,opt,step,coverage):
        safe_storage.storage_check(300_000_000)
        write(out/'teacher_training_cost.json',runtime.teacher.cost())
        return original_save(path,runtime,opt,step,coverage)
    def load(path,runtime,opt=None):
        state=original_load(path,runtime,opt);assert opt is not None and state['step']==target
        assert state['initialization']['v50_arm']==args.arm
        return state
    def protocol_write(path,value):
        if path.name=='protocol.json':value.update(v50_plan_sha256=identity['identity_sha256'],arm=args.arm,
            head_lr=1e-5,video_or_method_lr=1e-5,batch_size=1,accumulation=1,main_training_not_admitted=True,
            new_teacher_targets_stored_on_disk=False,teacher_RAM_max_entries=64,training='clean LIBERO10 only',independent_C0=True)
        original_write(path,value)
    core.Runtime,core.update,core.validate=factory,checked_update,validate
    core.save,core.load,core.write=save,load,protocol_write
    core.run(Namespace(label=out.parents[1].name,seed=0,updates=target,resume=None,small_fit=args.stage=='smallfit512',weight=.1),'warm_theia')
    physical=(out/'latest.pt').resolve();locked=physical.with_name(f'step_{target:05d}_locked.pt');assert not locked.exists()
    os.link(physical,locked);link_checkpoint(out/locked.name,locked)
    write(out/'locked_endpoint.json',dict(status='completed',step=target,checkpoint=str(locked),sha256=sha(locked)))

if __name__=='__main__':main()
