"""Native action/video update and optional loss on a separate labeled clean window."""
import torch
from .localization import direct_wrist, auxiliary

def actor(rt, item, i):
    hidden, meta = rt.action_conditioning_pass(item['current'], 100000+i)
    assert not meta['GT_future_in_condition'] and meta['camera_order'] == ['external', 'wrist']
    memories = rt.memories(hidden, item['current'])
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(500000+i)
        torch.cuda.manual_seed_all(500000+i)
        loss = rt.action_loss(memories, item)
    return loss, memories[0]

def current(rt,item,seed):
    hidden,meta=rt.action_conditioning_pass(item['current'],seed)
    assert meta['camera_order']==['external','wrist'] and not meta['GT_future_in_condition']
    return rt.memories(hidden,item['current'])[0]


def seed(row):
    w=row['window'];return 166000+10000*w['episode_index']+w['frame']


def update(rt,opt,ds,row,weight,projection,head,check=False):
    i=row['index'];item=ds.at(row['window']);assert item['key']==row['reference']['key'] and item['split']=='train'
    rt.train_mode(); opt.zero_grad(set_to_none=True)
    fm,_=actor(rt,item,i);fm.backward()
    video=None
    if item['future_valid'].all():
        v=rt.video_training_pass(item['current'],item['future_rgb'],110000+i);v.backward();video=float(v.detach())
    aux,evidence=None,None
    label=row['label']
    if label:
        labelled=ds.at(label['window']);assert labelled['split']=='train'
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(seed(label));torch.cuda.manual_seed_all(seed(label))
            with torch.set_grad_enabled(bool(weight)):
                mem=current(rt,labelled,seed(label));aux=auxiliary(mem, labelled['current'].proprio, label, projection, head[label['window']['task_index']])
            if check and weight:
                params=[p for p in rt.e.transformer.parameters() if p.requires_grad]
                grad,*lora=torch.autograd.grad(aux,[mem,*params],retain_graph=True,allow_unused=True)
                direct_wrist(grad)
                magnitude=sum(float(t.float().square().sum()) for t in lora if t is not None)**.5
                assert magnitude>0
                evidence=dict(video_lora_gradient=magnitude,only_current_visible_tokens_direct=True)
            if weight:(weight*aux).backward()
    clip=torch.nn.utils.clip_grad_norm_([p for p in rt.model.parameters() if p.requires_grad],1.)
    assert torch.isfinite(clip)
    opt.step()
    return dict(step=i+1,key=item['key'],action=float(fm.detach()),video=video,
                auxiliary=float(aux.detach()) if aux is not None else None,gradient=evidence)

def optimizer(runtime):
    params=[p for p in runtime.model.parameters() if p.requires_grad]
    assert params and all(p.dtype==torch.float32 for p in params)
    return torch.optim.AdamW(params,lr=1e-5,betas=(.9,.95),weight_decay=1e-8)
