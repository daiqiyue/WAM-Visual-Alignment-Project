"""Original action+video losses, no teacher, no Plus, no augmentation."""
import time
import torch
from v6.checkpoint import rng,restore_rng
from .core import action_loss


def update(rt,item,step,opt,interface):
    started=time.perf_counter();rt.train_mode();opt.zero_grad(set_to_none=True)
    features,mapping=rt.action_conditioning_pass(item['current'],100000+step)
    assert not mapping['GT_future_in_condition']
    torch.manual_seed(500000+step);torch.cuda.manual_seed_all(500000+step)
    action=action_loss(rt,features,item,interface)
    assert torch.isfinite(action);action.backward();del features
    action_value=float(action.detach());del action
    video_value=None
    if bool(item['future_valid'].all()):
        video=rt.video_training_pass(item['current'],item['future_rgb'],110000+step)
        assert torch.isfinite(video);video.backward();video_value=float(video.detach());del video
    active=[p for p in rt.model.parameters() if p.requires_grad]
    norm=torch.nn.utils.clip_grad_norm_(active,1.)
    assert torch.isfinite(norm)
    opt.step();torch.cuda.synchronize()
    return dict(step=step+1,sample=item['key'],episode_index=item['episode_index'],task_index=item['task_index'],
                action_loss=action_value,video_loss=video_value,grad_norm=float(norm),
                condition_input_contains_real_future=False,auxiliary_alignment_loss=None,
                seconds=time.perf_counter()-started,peak_allocated_bytes=torch.cuda.max_memory_allocated())


@torch.no_grad()
def evaluate(rt,data,indices,interface):
    before=rng();rt.model.eval();rows=[]
    try:
        for index in indices:
            item=data.get(index);features,_=rt.action_conditioning_pass(item['current'],900+index)
            torch.manual_seed(900+index);torch.cuda.manual_seed_all(900+index)
            loss=action_loss(rt,features,item,interface)
            assert torch.isfinite(loss)
            rows.append(dict(index=index,sample=item['key'],episode_index=item['episode_index'],
                             task_index=item['task_index'],action_FM_loss=float(loss)))
    finally:restore_rng(before)
    return dict(windows=len(rows),episodes=len({r['episode_index'] for r in rows}),samples=rows,
                mean_action_FM_loss=sum(r['action_FM_loss'] for r in rows)/len(rows))


def coverage(rows):
    # Actual retained updates only, not windows read for offline evaluation.
    return dict(optimizer_updates=len(rows),training_sample_exposures=len(rows),
                unique_windows=len({r['sample'] for r in rows}),unique_episodes=len({r['episode_index'] for r in rows}),
                windows=sorted({r['sample'] for r in rows}),episodes=sorted({r['episode_index'] for r in rows}),
                tasks=sorted({r['task_index'] for r in rows}),repeated_diffusion_batch=4,
                independent_demonstrations_count=len({r['episode_index'] for r in rows}))
