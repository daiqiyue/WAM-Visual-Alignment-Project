"""Same native action/video/reference objectives, optional current-mean loss.

Three independent conditions share native architecture and trainable scope:
none, task_mean (zero within-task residual target), teacher_mean. This file
implements the objective; full optimizer/recovery qualification is required
before admitting any long training run.
"""
import torch

from policy_reference_alignment import core as reference
from policy_reference_alignment.objective import masked_reference_loss
from native_kv_weight_followup.update import action_seed
from v508_paired_visual_training_path.losses import capture
from .objective import current_means

MODES=('none','task_mean','teacher_mean')


def supervised_action(runtime,item,index):
    """Capture only the student action pass, after the separate fixed reference."""
    features,mapping=runtime.action_conditioning_pass(item['current'],100000+index)
    assert not mapping['GT_future_in_condition'] and mapping['camera_order']==['external','wrist']
    assert features[17].shape==(1,784,2048)
    memories=runtime.memories(features,item['current'])
    predictions=[]
    decoder=runtime.model.action_model.native.action_decoder
    handle=decoder.register_forward_hook(lambda module,args,output:predictions.append(output))
    try:
        with action_seed(index),capture(runtime.model.action_model) as outputs:
            action=runtime.action_loss(memories,item)
    finally:
        handle.remove()
    assert len(predictions)==1 and runtime.model.action_model._memories is None
    velocity=predictions[0][:,-8:]
    assert velocity.shape==(4,8,8)
    return action,velocity,current_means(outputs)


def update(runtime,opt,data,row,mode,weight,targeter,teacher=None):
    assert mode in MODES and weight>=0
    if mode=='none':
        assert weight==0 and teacher is None
        result=reference.update(runtime,opt,data,row,0.,None,beta=1.)
        return dict(result,mode=mode,mean_loss=None,mean_weight=0.)
    assert targeter is not None and ((teacher is not None)==(mode=='teacher_mean'))
    index=row['index'];item=data.at(row['window'])
    assert item['split']=='train' and item['key']==row['reference']['key']
    runtime.train_mode();opt.zero_grad(set_to_none=True)
    teacher_means=teacher.current(item,data).mean(-2) if teacher is not None else None
    _,fixed_velocity=runtime.fixed_reference(item,index)
    assert not fixed_velocity.requires_grad and fixed_velocity.shape==(4,8,8)
    action,velocity,means=supervised_action(runtime,item,index)
    anchor=masked_reference_loss(velocity,fixed_velocity,item['action_mask'])
    normalized=targeter.normalize_student(means,[item['task_index']])
    target=targeter.target(teacher_means,[item['task_index']]) if teacher_means is not None else torch.zeros_like(normalized).detach()
    auxiliary=(normalized-target).square().mean()
    assert all(torch.isfinite(t) for t in (action,anchor,auxiliary))
    # Keep the exact original action+beta1-reference graph at weight0.
    loss=action;loss=loss+1.*anchor
    if weight:loss=loss+weight*auxiliary
    loss.backward()
    av,rv,mv=float(action.detach()),float(anchor.detach()),float(auxiliary.detach())
    del loss,action,velocity,means,anchor,auxiliary,normalized,target,teacher_means,fixed_velocity
    video_value=None
    if bool(item['future_valid'].all()):
        video=runtime.video_training_pass(item['current'],item['future_rgb'],110000+index)
        assert torch.isfinite(video);video.backward();video_value=float(video.detach());del video
    norm=torch.nn.utils.clip_grad_norm_([v for v in runtime.model.parameters() if v.requires_grad],1.)
    assert torch.isfinite(norm);opt.step()
    return dict(step=index+1,key=item['key'],action=av,video=video_value,
                reference_loss=rv,reference_weight=1.,gradient_norm=float(norm),
                mode=mode,mean_loss=mv,mean_weight=weight)


def validation(runtime,teacher,targeter,indices):
    """All common held-out windows, no fixed-reference forward or parameter step."""
    import numpy as np
    from statistics import mean
    from v6.data import Windows
    from v124_future_noise_medoid.consensus import normalized_actions
    data=Windows('validation');runtime.model.eval();rows=[]
    with torch.no_grad():
        for index in indices:
            item=data.get(index);target=teacher.current(item,data).mean(-2)
            action,_,mu=supervised_action(runtime,item,index)
            normalized=targeter.normalize_student(mu,[item['task_index']])
            predicted=targeter.target(target,[item['task_index']])
            mse=(normalized-predicted).square().mean((0,2,3,4))
            task=normalized.square().mean((0,2,3,4))
            commands=normalized_actions(runtime.predict_action(item['current'],168000+index),runtime.adapter.stats)
            delta=np.abs(commands[:,:6]-item['actions'][:,:6]);mask=item['action_mask'][:,:6].astype(bool)
            rows.append(dict(index=index,key=item['key'],episode=item['episode_index'],
              action_fm=float(action),mae=float(delta[mask].mean()),first_four=float(delta[:4][mask[:4]].mean()),
              teacher_mean_MSE=mse.cpu().tolist(),task_mean_MSE=task.cpu().tolist()))
    assert runtime.teacher is None and runtime.model.action_model._memories is None
    return dict(windows=rows,episodes=len({r['episode'] for r in rows}),action_fm=mean(r['action_fm'] for r in rows),
      action_mae=mean(r['mae'] for r in rows),first_four=mean(r['first_four'] for r in rows),
      teacher_mean_MSE=np.mean([r['teacher_mean_MSE'] for r in rows],axis=0).tolist(),
      task_mean_MSE=np.mean([r['task_mean_MSE'] for r in rows],axis=0).tolist(),
      video_validation_loss=None,reference_validation_loss=None,
      validation_scope='All142 fixed windows/71episodes. Teacher/reference are not actor inputs. Video/reference validation losses not measured.')
