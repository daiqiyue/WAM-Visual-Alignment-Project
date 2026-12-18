"""S-VAM RMS matching and intervention on the action path, from v4 and v5."""
import hashlib
import torch
from v3.common import write
from v3.evaluate import Policy as NativePolicy

def match_scale(source,reference):
 dims=(-2,-1);return source*(reference.square().mean(dims,keepdim=True).sqrt()/source.square().mean(dims,keepdim=True).sqrt().clamp_min(1e-8))

class FusionIntervention:
 def __init__(self,runtime,out):
  self.runtime=runtime;self.fusion=runtime.model.svam_fusion;self.original=self.fusion.forward;self.condition='native';self.dest=None;self.chunk=0;self.saved_tensor=False;self.out=out
  self.fusion.output.register_forward_hook(self.capture);self.fusion.forward=self.forward
 def capture(self,module,inputs,output):self.residual=output.detach()
 def forward(self,features,pred):
  changed=pred;first=self.chunk==0
  if first:before=(torch.get_rng_state().clone(),torch.cuda.get_rng_state().clone())
  if self.condition!='native':
   changed={k:x.clone() for k,x in pred.items()}
   for branch in ['semantic','geometry']:
    x=pred[branch];assert x.shape[1:4]==(5,2,256)
    future=x[:,1:];replacement=x[:,:1].expand_as(future) if self.condition=='repeat_predicted_current' else future.flip(1)
    changed[branch][:,1:]=match_scale(replacement,future)
    assert torch.equal(changed[branch][:,:1],x[:,:1])
    old_rms=future.square().mean((-2,-1)).sqrt();new_rms=changed[branch][:,1:].square().mean((-2,-1)).sqrt();assert torch.allclose(old_rms,new_rms,rtol=2e-6,atol=2e-7)
  if first:
   assert torch.equal(before[0],torch.get_rng_state()) and torch.equal(before[1],torch.cuda.get_rng_state()),'Intervention consumed RNG'
  value=self.original(features,changed)
  if first:
   write(self.dest/'intervention.json',{'condition':self.condition,'semantic_and_geometry_changed_together':self.condition!='native','T0_preserved':True,'views_preserved':True,'raw_video_preserved':True,'current_reference_preserved':True,'RMS_match_dims':'patch,channel separately at each future time/view; same v4 match_scale','RNG_unchanged_by_intervention':True,'no_real_future_input':True})
   if self.condition=='native':
    orig=features.float();res=self.residual.float();assert torch.equal(value,orig+res)
    dtype=self.runtime.model.action_model.dtype;old=orig.to(dtype);new=value.to(dtype);fpchanged=value!=orig;effective=new.float()-old.float();effective_changed=effective!=0
    quant={'features_dtype':str(features.dtype),'residual_dtype':str(self.residual.dtype),'addition_dtype':str(value.dtype),'action_head_cast_dtype':str(dtype),'elements':orig.numel(),'unadded_residual_nonzero_fraction':float((res!=0).float().mean()),'FP32_add_changed_fraction':float(fpchanged.float().mean()),'native_head_cast_changed_fraction':float(effective_changed.float().mean()),'FP32_changed_but_head_cast_identical_fraction':float((fpchanged&~effective_changed).float().mean()),'true_residual_RMS':float(res.square().mean().sqrt()),'effective_head_cast_delta_RMS':float(effective.square().mean().sqrt()),'raw_feature_RMS':float(orig.square().mean().sqrt()),'fusion_output_weight_Frobenius':float(self.fusion.output.weight.norm()),'fusion_output_bias_L2':float(self.fusion.output.bias.norm()),'note':'Actual FP32 addition followed by unchanged native head cast; not a BF16-add alternative policy or a claim of quantization failure'}
    write(self.dest/'fusion_precision.json',quant)
    if not self.saved_tensor:
     torch.save({'raw':features.detach().cpu(),'true_residual':self.residual.detach().cpu(),'actual_FP32_fused':value.detach().cpu(),'metrics':quant},self.out/'bounded_fusion_tensors.pt');self.saved_tensor=True
  return value


class Policy(NativePolicy):
 def __init__(self,runtime,hook):super().__init__(runtime);self.hook=hook
 def action(self,current,seed):
  if self.calls==0:write(self.hook.dest/'first_input.json',{'image_sha256':hashlib.sha256(current.image.tobytes()).hexdigest(),'wrist_sha256':hashlib.sha256(current.wrist_image.tobytes()).hexdigest(),'proprio_sha256':hashlib.sha256(current.proprio.tobytes()).hexdigest(),'instruction':current.instruction})
  self.hook.chunk=self.calls
  return super().action(current,seed)
