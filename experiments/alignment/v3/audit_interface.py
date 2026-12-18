from .common import *
import numpy as np
import torch
from src.data import LiberoWindows
from src.runtime import CosmosRuntime
from .runtime import V3Runtime

@torch.no_grad()
def main():
 out=BASE/'outputs/interface_audit';out.mkdir(parents=True,exist_ok=True)
 write(out/'status.json',{'status':'running','job_id':os.environ.get('SLURM_JOB_ID')})
 try:
  torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
  runtime=V3Runtime(out,'continued_baseline',action_update='lora',seed=0);e=runtime.e;current=LiberoWindows('train').get(0)['current']
  report={'GPU':torch.cuda.get_device_name(),'job_id':os.environ.get('SLURM_JOB_ID'),'C0':runtime.c0['identity_sha256'],'samples':[],'native_source':'pinned Cosmos25FeatureExtractor.forward, original action head'}
  for seed in [17,81,319]:
   image=runtime.adapter.image(current);inputs=runtime.model.backbone_interface.build_cosmos_inputs(images=[[image]],instructions=[current.instruction])
   native_pixels=e._coerce_videos_to_bcthw(inputs['videos'],height=224,width=448).to(device='cuda',dtype=e.vae.dtype)
   old_pixels=torch.from_numpy(image.copy()).permute(2,0,1)[None,:,None].cuda().to(e.vae.dtype)/127.5-1
   # The native device property follows its first text-encoder parameter.
   # Runtime prompt caching offloads it; restore native placement before every native comparison.
   e.text_encoder.cuda()
   e._register_hook()
   with torch.autocast('cuda',dtype=torch.bfloat16):
    native=e(prompts=[current.instruction],videos=inputs['videos'],height=224,width=448,num_inference_steps=1,generator=torch.Generator(device='cuda').manual_seed(seed),num_frames_out=5,conditional_frame_timestep=float(runtime.adapter.config.framework.cosmos25.conditional_frame_timestep))
   native=e._cached_hidden[-1].detach().clone();e._hook_handle.remove();e._hook_handle=None;e._cached_hidden.clear()
   # Invoke actual v2 helpers on the same loaded C0, bypassing v3 overrides.
   prepared_old=CosmosRuntime.prepare_current(runtime,current,seed,1)
   sigma=prepared_old['scheduler'].sigmas[0].cuda().to(e.transformer.dtype).reshape(1)
   _,old_features=CosmosRuntime.forward_video(runtime,prepared_old,prepared_old['z'],sigma,(17,))
   actual,mapping=runtime.action_conditioning_pass(current,seed,layers=(8,17));prepared=runtime.prepare_current(current,seed,1)
   state=torch.from_numpy(np.stack([np.sin(current.proprio),np.cos(current.proprio)],axis=-1).reshape(1,1,-1)).cuda().to(e.transformer.dtype)
   def head(features):
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
     torch.manual_seed(seed+1);torch.cuda.manual_seed_all(seed+1)
     return runtime.model.action_model.predict_action(features,state).float()
   native_action=head(native);new_action=head(actual[17]);old_action=head(old_features[17])
   # The action model receives all784 memory tokens, without a temporal mask.
   trace=[]
   def memory_hook(module,args,kwargs):
    trace.append({'KV_shape':list(kwargs['encoder_hidden_states'].shape),'encoder_attention_mask':None if kwargs.get('encoder_attention_mask') is None else list(kwargs['encoder_attention_mask'].shape)})
   h=runtime.model.action_model.model.register_forward_pre_hook(memory_hook,with_kwargs=True);head(actual[17]);h.remove()
   changed=prepared['z'].clone();changed[:,:,1:]=0
   _,without_noise=runtime.forward_video(prepared,changed,sigma,(17,))
   noise_effect=float((actual[17]-without_noise[17]).abs().max());action_effect=float((head(actual[17])-head(without_noise[17])).abs().max())
   future_removed=actual[17].clone();future_removed[:,392:]=0
   read_effect=float((head(actual[17])-head(future_removed)).abs().max())
   row={'seed':seed,'native_vs_v2_pixel_max_abs':float((native_pixels-old_pixels).abs().max()),'native_vs_v2_hidden_max_abs':float((native-old_features[17]).abs().max()),'native_vs_v2_action_max_abs':float((native_action-old_action).abs().max()),'native_vs_v3_hidden_max_abs':float((native-actual[17]).abs().max()),'native_vs_v3_hidden_rms':float((native.float()-actual[17].float()).square().mean().sqrt()),'native_vs_v3_action_max_abs':float((native_action-new_action).abs().max()),'native_vs_v3_action_rms':float((native_action-new_action).square().mean().sqrt()),'future_noise_changes_hidden_max_abs':noise_effect,'future_noise_changes_action_max_abs':action_effect,'removing_future_memory_changes_action_max_abs':read_effect,'memory_trace':trace[:1],'mapping':mapping,'future_mask_sum':float(prepared['mask'][:,:,1:].sum()),'current_mask_sum':float(prepared['mask'][:,:,:1].sum()),'latent_time_slots':prepared['z'].shape[2],'initial_noise_hash':__import__('hashlib').sha256(prepared['z'].cpu().numpy().tobytes()).hexdigest()}
   report['samples'].append(row);write(out/'audit.json',report)
   assert row['native_vs_v3_hidden_max_abs']==0 and row['native_vs_v3_action_max_abs']==0,row
   assert noise_effect>0 and action_effect>0 and read_effect>0 and trace[0]['KV_shape']==[1,784,2048]
   print(json.dumps(row),flush=True)
  report['passed']=True;report['conclusion']='v2 had392 current and392 future memory tokens, future from independent Gaussian noise; v3 fixes native pixel normalization and float32 timestep/autocast numerical fidelity, not missing future interface'
  write(out/'audit.json',report);write(out/'status.json',{'status':'completed','job_id':os.environ.get('SLURM_JOB_ID'),'passed':True})
 except Exception:
  import traceback
  write(out/'status.json',{'status':'failed','job_id':os.environ.get('SLURM_JOB_ID'),'error':traceback.format_exc()});raise
if __name__=='__main__':main()
