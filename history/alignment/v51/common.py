"""Independent full-data DINOv3 branch; immutable qualification sources reused."""
import torch
from torch.nn import functional as F
from v33.common import ROOT,SHARED,allocation,digest,now,sha,write
from v6.checkpoint import rng,restore_rng
from v50.runtime import Runtime
BASE=ROOT/'alignment/v51'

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
            j=next((i+offset)%len(rows) for offset in range(1,len(rows)) if rows[(i+offset)%len(rows)]['task_index']!=row['task_index'])
            pred,_,mask=readouts[i];wrong=readouts[j][1]
            loss=((1-F.cosine_similarity(pred,wrong,dim=-1))*mask).sum()/mask.sum()
            row['wrong_task_alignment_loss']=float(loss);row['correct_over_wrong_task_margin']=float(loss)-row['alignment_loss']
    finally:restore_rng(before)
    return dict(samples=rows,windows=len(rows),episodes=len({r['sample'].split(':')[0] for r in rows}),
        **{'mean_'+key:sum(r[key] for r in rows)/len(rows) for key in ['action_loss','alignment_loss','wrong_task_alignment_loss','correct_over_wrong_task_margin']},
        readout_scope='Correct and fixed next-task labels are loss/readout only; not semantic truth or control benefit. Future RGB+2 represents compressed future group.')

