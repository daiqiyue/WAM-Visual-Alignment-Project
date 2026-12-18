"""Original FM objective with fully trainable fresh head and frozen C0."""
import numpy as np
import torch
from v6.checkpoint import rng,restore_rng
from .head import LAYERS


def indices(size,step,batch_size):
    return np.random.default_rng(1110000+step).integers(0,size,size=batch_size).tolist()


def batch(cache,selected,device):
    rows=[cache[index] for index in selected]
    features={k:torch.stack([r['features'][k] for r in rows]).to(device) for k in LAYERS}
    return features,torch.stack([r['actions'] for r in rows]).to(device),\
        torch.stack([r['mask'] for r in rows]).to(device),torch.stack([r['state'] for r in rows]).to(device)


def update(rt,cache,step,opt,p):
    rt.model.train();opt.zero_grad(set_to_none=True)
    selected=indices(len(cache),step,p['batch_windows'])
    device=next(rt.model.parameters()).device
    features,actions,mask,state=batch(cache,selected,device)
    torch.manual_seed(500000+step)
    if device.type=='cuda':torch.cuda.manual_seed_all(500000+step)
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=device.type=='cuda'):
        loss=rt.model(features,actions,mask,state,repeats=p['action_noise_repeats'])
    assert torch.isfinite(loss) and float(mask.sum())>0
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(rt.model.parameters(),1.)
    assert torch.isfinite(norm) and float(norm)>0
    opt.step()
    return dict(step=step+1,batch_cache_indices=selected,action_FM=float(loss.detach()),gradient_norm=float(norm),
        batch_windows=len(selected),noise_repeats=p['action_noise_repeats'],encoder_updated=False,
        visual_alignment_loss=None,video_loss=None,real_future_images_in_policy_input=False)


@torch.no_grad()
def validate(rt,cache,p):
    saved=rng();rt.model.eval();device=next(rt.model.parameters()).device;rows=[]
    try:
        for i,item in enumerate(cache):
            features,actions,mask,state=batch(cache,[i],device)
            torch.manual_seed(900+item['index'])
            if device.type=='cuda':torch.cuda.manual_seed_all(900+item['index'])
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=device.type=='cuda'):
                loss=rt.model(features,actions,mask,state,repeats=p['action_noise_repeats'])
            assert torch.isfinite(loss)
            rows.append(dict(index=item['index'],sample=item['sample'],episode_index=item['episode_index'],
                             task_index=item['task_index'],action_FM=float(loss)))
    finally:restore_rng(saved)
    return dict(windows=len(rows),episodes=len({r['episode_index'] for r in rows}),samples=rows,
        mean_action_loss=sum(r['action_FM'] for r in rows)/len(rows),scope='clean offline validation, not control success')


def coverage(cache,used,updates,p):
    rows=[cache[i] for i in sorted(used)]
    return dict(updates=updates,training_window_exposures=updates*p['batch_windows'],
        action_noise_evaluations=updates*p['batch_windows']*p['action_noise_repeats'],
        unique_windows=len(rows),unique_episodes=len({r['episode_index'] for r in rows}),
        used_cache_indices=sorted(used),windows=sorted(r['sample'] for r in rows),
        episodes=sorted({r['episode_index'] for r in rows}),
        repeated_noise_is_not_independent_demonstrations=True)
