"""Four predeclared windows, C0 initialization, no optimizer or simulator."""
import hashlib
import json
import os
from pathlib import Path
import statistics
import time
import torch
from v6.data import Windows
from .train import runtime_factory
from .augmentation import augment_current
from .consistency import memory_consistency

BASE=Path(__file__).resolve().parent

def main():
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    plan=json.loads((BASE/'evidence/gradient_plan.json').read_text())
    for source,digest in plan['sources'].items():
        assert hashlib.sha256(Path(source).read_bytes()).hexdigest()==digest
    out=BASE/'outputs/gradient_diagnostic_attempt0';out.mkdir(parents=True,exist_ok=True)
    assert not (out/'status.json').exists()
    started=time.monotonic()
    state=dict(status='running',job_id=os.environ['SLURM_JOB_ID'],optimizer_updates=0,simulator_rollouts=0)
    (out/'status.json').write_text(json.dumps(state,indent=2)+'\n')
    runtime=runtime_factory(out,'memory_consistency',0);runtime.train_mode()
    data=Windows('validation')
    params=[(n,p) for n,p in runtime.model.named_parameters() if p.requires_grad]
    video_ids={id(p) for p in runtime.e.transformer.parameters() if p.requires_grad}
    groups={}
    for i,(name,p) in enumerate(params):
        group='video_LoRA' if id(p) in video_ids else 'memory_bridge' if name.startswith('action_model.bridge.') else 'native_action_LoRA'
        groups.setdefault(group,[]).append(i)
    groups['representation']=groups['video_LoRA']+groups['memory_bridge']
    groups['all']=list(range(len(params)))
    tensors=[p for _,p in params]
    def gradients(loss,retain=False):
        return [torch.zeros_like(p,dtype=torch.float32) if g is None else g.detach().float()
                for p,g in zip(tensors,torch.autograd.grad(loss,tensors,allow_unused=True,retain_graph=retain))]
    rows=[]
    for position,index in enumerate(plan['validation_indices']):
        item=data.get(index)
        features,_=runtime.action_conditioning_pass(item['current'],900+index)
        memories=runtime.memories(features,item['current']);target=[m.detach() for m in memories]
        torch.manual_seed(900+index);torch.cuda.manual_seed_all(900+index)
        clean=.5*runtime.action_loss(memories,item);clean_value=float(clean.detach())
        clean_grad=gradients(clean);del features,memories,clean
        augmented,_=augment_current(item['current'],1900000+index)
        features,_=runtime.action_conditioning_pass(augmented,900+index)
        memories=runtime.memories(features,augmented)
        torch.manual_seed(900+index);torch.cuda.manual_seed_all(900+index)
        augaction=.5*runtime.action_loss(memories,item)
        alignment=memory_consistency(memories,target)
        augvalue=float(augaction.detach());alignvalue=float(alignment.detach())
        aug_grad=gradients(augaction,retain=True);align_grad=gradients(alignment)
        action_grad=[a+b for a,b in zip(clean_grad,aug_grad)]
        del features,memories,target,augaction,alignment,clean_grad,aug_grad
        if bool(item['future_valid'].all()):
            video=runtime.video_training_pass(item['current'],item['future_rgb'],110000+index)
            video_value=float(video.detach());video_grad=gradients(video);del video
        else:video_value=None;video_grad=[torch.zeros_like(p,dtype=torch.float32) for p in tensors]
        main_grad=[a+b for a,b in zip(action_grad,video_grad)]
        metrics={}
        for group,indices in groups.items():
            norms={key:float(torch.sqrt(sum(v[i].square().sum() for i in indices)))
                   for key,v in [('action',action_grad),('video',video_grad),('main',main_grad),('alignment_unweighted',align_grad)]}
            dot=float(sum((main_grad[i]*align_grad[i]).sum() for i in indices))
            metrics[group]={**norms,'alignment_main_cosine':dot/max(norms['main']*norms['alignment_unweighted'],1e-30),
                'weight01_alignment_to_main_norm':.1*norms['alignment_unweighted']/max(norms['main'],1e-30)}
        assert metrics['native_action_LoRA']['alignment_unweighted']==0
        row=dict(validation_index=index,sample=item['key'],task_index=item['task_index'],
            clean_action_half=clean_value,augmented_action_half=augvalue,video_loss=video_value,
            consistency_loss=alignvalue,groups=metrics,GT_future_conditioning=False)
        rows.append(row)
        with (out/'measurements.jsonl').open('a') as stream:stream.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True)
        del main_grad,action_grad,video_grad,align_grad
    ratio=statistics.median(r['groups']['representation']['alignment_unweighted']/max(r['groups']['representation']['main'],1e-30) for r in rows)
    proposed=max(.1,min(10.,.2/max(ratio,1e-30)))
    result=dict(status='completed',windows=4,rows=rows,median_representation_unweighted_alignment_to_main_norm=ratio,
        proposed_weight_for_20_percent_representation_gradient=proposed,
        weight_rule='0.2 / median per-window unweighted auxiliary/main representation gradient norm ratio, clipped[0.1,10]',
        interpretation='local C0 gradient calibration only; no claim of performance or later gradients',
        optimizer_updates=0,simulator_rollouts=0,elapsed_seconds=time.monotonic()-started,plan_sha256=plan['identity_sha256'])
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    state.update(status='completed',windows_completed=4,elapsed_seconds=time.monotonic()-started)
    (out/'status.json').write_text(json.dumps(state,indent=2)+'\n')

if __name__=='__main__':main()
