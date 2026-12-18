"""Native action/video objectives plus a detached, fixed common-policy anchor.

No changed model registration, inference interface, noise schedule or optimizer.
The reference uses all original noised demonstration action inputs during FM
training; only the reference LOSS excludes padded dimensions/times.
"""
import gc
import hashlib
import torch
from c0_reference_primitive.reference import FrozenParameterReference
from c0_reference_primitive.gpu_check.run import ActionVelocity
from native_kv_weight_followup.update import action_seed, action_and_alignment, CurrentTeacher
from native_kv_weight_followup.training import state, validation
from native_kv_weight_followup.state_digest import digest_state
from .objective import masked_reference_loss


def reference_fingerprint(runtime):
    h = hashlib.sha256()
    for name,value in runtime.fixed_reference.parameters.items():
        assert name.startswith('policy.')
        h.update(name[len('policy.'):].encode())
        h.update(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def restore(out, p):
    from native_kv_weight_followup.segments import checked as original
    from native_kv_weight_followup.training import restore as original_restore
    runtime,opt = original_restore(out,original())
    runtime.fixed_reference = FrozenParameterReference(ActionVelocity(runtime),devices=(torch.cuda.current_device(),))
    assert len(runtime.fixed_reference.parameters) == 336
    assert runtime.fixed_reference.parameter_elements == 8160256
    assert reference_fingerprint(runtime) == p['initialization']['fingerprint']
    return runtime,opt


def dispose(runtime):
    # Break Runtime -> reference -> wrapper -> Runtime cycle before caller del.
    del runtime.fixed_reference


def noise_hooks(runtime, captured):
    """Capture native noised actions and diffusion-time embedding inputs."""
    native = runtime.model.action_model.native
    # Native ActionDiT.forward calls action_encoder(noisy_trajectory,t_discretized).
    # Both inputs are positional tensors in the already locked vendor source.
    modules = [('action_encoder',native.action_encoder)]
    def collect(name):
        def hook(module,args):
            values=tuple(x.detach().cpu().clone() for x in args if isinstance(x,torch.Tensor))
            assert len(values)==2, 'Expected native noised actions and discretized diffusion time'
            captured.append((name,values))
        return hook
    return [module.register_forward_pre_hook(collect(name)) for name,module in modules]


def forward(runtime,item,index,target,diagnostic=False):
    ref_inputs,student_inputs = [],[]
    hooks = noise_hooks(runtime,ref_inputs) if diagnostic else []
    try:
        _,reference = runtime.fixed_reference(item,index)
    finally:
        for h in hooks:h.remove()
    assert not reference.requires_grad and reference.shape == (4,8,8)
    features,mapping = runtime.action_conditioning_pass(item['current'],100000+index)
    assert not mapping['GT_future_in_condition'] and mapping['camera_order'] == ['external','wrist']
    assert features[17].shape == (1,784,2048)
    memories = runtime.memories(features,item['current'])
    captured=[]
    hook=runtime.model.action_model.native.action_decoder.register_forward_hook(lambda m,a,o:captured.append(o))
    hooks=noise_hooks(runtime,student_inputs) if diagnostic else []
    try:
        with action_seed(index):
            action,auxiliary=action_and_alignment(runtime,memories,item,target)
    finally:
        hook.remove()
        for h in hooks:h.remove()
    assert len(captured)==1 and runtime.model.action_model._memories is None
    prediction=captured[0][:,-8:]
    assert prediction.shape == reference.shape
    anchor=masked_reference_loss(prediction,reference,item['action_mask'])
    evidence=None
    if diagnostic:
        from v34.verify_training import same_values
        assert same_values(ref_inputs,student_inputs), 'Reference/student noised actions or diffusion time differ'
        evidence=dict(same_native_action_and_time_inputs=True,
                      captured_native_modules=[n for n,_ in ref_inputs],
                      reference_detached=True,velocity_shape=list(prediction.shape),
                      valid_coordinates=int(torch.as_tensor(item['action_mask']).sum())*4)
    return action,auxiliary,anchor,evidence


def anchor_gradient_probe(runtime,item,index):
    runtime.train_mode()
    action,auxiliary,anchor,evidence=forward(runtime,item,index,None,True)
    assert float(anchor)>0
    video=[v for v in runtime.e.transformer.parameters() if v.requires_grad]
    bridge=[v for v in runtime.model.action_model.bridge.parameters() if v.requires_grad]
    grads=torch.autograd.grad(anchor,video+bridge,allow_unused=True)
    def norm(values):return sum(float(v.float().square().sum()) for v in values if v is not None)**.5
    evidence.update(masked_anchor=float(anchor),video_gradient=norm(grads[:len(video)]),bridge_gradient=norm(grads[len(video):]))
    assert evidence['video_gradient']>0 and evidence['bridge_gradient']>0
    assert all(v.grad is None and not v.requires_grad for v in runtime.fixed_reference.parameters.values())
    return evidence


def update(runtime,opt,data,row,weight,teacher=None,diagnostic=False,beta=1.):
    index=row['index'];item=data.at(row['window'])
    assert item['split']=='train' and item['key']==row['reference']['key']
    assert (teacher is None)==(weight==0)
    runtime.train_mode();opt.zero_grad(set_to_none=True)
    target=teacher.current(item,data) if teacher is not None else None
    action,auxiliary,anchor,evidence=forward(runtime,item,index,target,diagnostic)
    assert torch.isfinite(action) and (auxiliary is None or torch.isfinite(auxiliary))
    loss=action if auxiliary is None else action+weight*auxiliary
    # Still execute reference forward at beta0, but preserve original graph/math.
    if beta:loss=loss+beta*anchor
    loss.backward()
    av=float(action.detach());uv=float(auxiliary.detach()) if auxiliary is not None else None
    rv=float(anchor.detach())
    del action,auxiliary,anchor,loss,target
    video_value=None
    if bool(item['future_valid'].all()):
        video=runtime.video_training_pass(item['current'],item['future_rgb'],110000+index)
        assert torch.isfinite(video);video.backward();video_value=float(video.detach());del video
    norm=torch.nn.utils.clip_grad_norm_([p for p in runtime.model.parameters() if p.requires_grad],1.)
    assert torch.isfinite(norm);opt.step()
    return dict(step=index+1,key=item['key'],action=av,video=video_value,auxiliary=uv,
                gradient_norm=float(norm),weight=weight,gradient=evidence,
                reference_loss=rv,reference_weight=beta)
