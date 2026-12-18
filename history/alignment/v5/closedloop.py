"""Locked seed0 S-VAM future-only interventions on old development inputs."""
from .common import *
import argparse,time,traceback,multiprocessing,shutil
import numpy as np
import torch
from torch.nn import functional as F
from v4.model_tools import load_runtime
from v4.diagnose_svam import match_scale
from v3.evaluate import Policy as NativePolicy,run_trial
from v3.formal_render import render_server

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

def main():
 p=argparse.ArgumentParser();p.add_argument('--mode',choices=['svam_cosmos','svam_structure_control'],required=True);p.add_argument('--limit-cases',type=int,default=20);p.add_argument('--resume',action='store_true');args=p.parse_args();plan=verify();assert os.environ.get('SLURM_JOB_ID')
 source_lock=json.loads((BASE/'source_lock.json').read_text());assert all(sha(ROOT/k)==v for k,v in source_lock.items())
 out=BASE/'outputs/closedloop'/args.mode;out.mkdir(parents=True,exist_ok=True);contract={'plan':plan['identity_sha256'],'sources':source_lock,'mode':args.mode,'checkpoint':next(r for r in plan['models'] if r['mode']==args.mode),'policy_seed':7};previous=json.loads((out/'status.json').read_text()) if (out/'status.json').exists() else None
 if previous:
  assert args.resume and previous['contract']==contract,'Explicit compatible resume required'
  history=out/'status_history';history.mkdir(exist_ok=True);write(history/(str(time.time_ns())+'.json'),previous)
 status={'status':'running','contract':contract,'job_id':os.environ['SLURM_JOB_ID'],'results':[],'planned_trials':60,'new_training':False,'role':'new exploratory old-development ablation'};write(out/'status.json',status);started=time.perf_counter()
 try:
  runtime,checkpoint=load_runtime(args.mode,out);assert checkpoint==contract['checkpoint'];assert 'H100' in torch.cuda.get_device_name();hook=FusionIntervention(runtime,out);policy=Policy(runtime,hook);context=multiprocessing.get_context('spawn')
  status['hardware']=torch.cuda.get_device_name()
  for suite in ['clean','plus']:
   selected=[s for s in plan['cases'][:args.limit_cases] if s['suite']==suite]
   if not selected:continue
   folder=out/suite;folder.mkdir(exist_ok=True);parent,child=context.Pipe();process=context.Process(target=render_server,args=(child,suite,str(folder),runtime.mode));process.start();child.close()
   try:
    for spec in selected:
     inputs=[];states=[]
     for condition in plan['conditions']:
      dest=folder/spec['case_id']/condition;dest.mkdir(parents=True,exist_ok=True);meta=dest/'metadata.json'
      if meta.exists() and json.loads(meta.read_text()).get('status')=='completed':
       result=json.loads(meta.read_text());assert args.resume and result['v5_contract']==digest(contract);assert result['reset_and_all_chunk_seeds_verified']
      else:
       if any(dest.iterdir()):
        archived=dest.with_name(dest.name+'_incomplete_'+str(time.time_ns()));dest.rename(archived);dest.mkdir()
       hook.condition=condition;hook.dest=dest;result=run_trial(policy,process,parent,spec['spec'],dest);result.update(v5_contract=digest(contract),mode=args.mode,condition=condition,case_id=spec['case_id'],task_index=spec['task_index'],base_task_name=spec['spec']['base_task_name'],suite_v5=suite,checkpoint_sha256=checkpoint['sha256'],source='new v5 exposed development',job_id=os.environ['SLURM_JOB_ID']);write(meta,result)
      trace=[json.loads(x) for x in (dest/'action_trace.jsonl').read_text().splitlines()];assert len(trace)==(result['steps']+7)//8 and all(t['chunk']==i and t['video_seed']==7+i and t['action_seed']==8+i for i,t in enumerate(trace));reset=json.loads((dest/'reset.json').read_text());assert reset['counter']==0 and reset['reference_cache_entries_after']==0
      inputs.append(json.loads((dest/'first_input.json').read_text()));states.append(np.load(dest/'initial_sim_state.npy'))
      status['results'].append({'metadata':str(meta.relative_to(ROOT)),'case_id':spec['case_id'],'condition':condition,'steps':result['steps'],'seconds':result.get('seconds',result.get('elapsed_seconds'))});write(out/'status.json',status)
      print(json.dumps({'completed_trials':len(status['results']),'case_id':spec['case_id'],'condition':condition,'timing_only_seconds':status['results'][-1]['seconds'],'outcome_deliberately_not_printed':True}),flush=True)
     assert all(x==inputs[0] for x in inputs),'Initial observations differ across paired conditions'
     assert all(np.array_equal(x,states[0]) for x in states),'Initial physics differ across paired conditions'
     write(folder/spec['case_id']/'pairing.json',{'paired_initial_states_exact':True,'paired_initial_images_proprio_instruction_exact':True,'same_RNG_rules':True,'not_same_states_after_policies_diverge':True,'conditions':plan['conditions']})
   finally:
    if process.is_alive():parent.send(('stop',));process.join(5)
    if process.is_alive():process.terminate();process.join(5)
    parent.close()
  status.update(status='completed' if len(status['results'])==60 else 'completed_fixed_smoke_subset',segment_seconds=time.perf_counter()-started,peak_allocated_bytes=torch.cuda.max_memory_allocated());verify()
 except Exception:status.update(status='infrastructure_error',error=traceback.format_exc());raise
 finally:write(out/'status.json',status)
if __name__=='__main__':main()
