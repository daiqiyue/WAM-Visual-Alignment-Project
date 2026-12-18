"""Resident parent policy and one resident renderer per suite, explicit trial reset."""
from .common import *
import argparse,multiprocessing,time,traceback
import numpy as np
import torch
from .methods import setup,freeze_identity
from src.runtime import CosmosRuntime

class Proxy:
 def __init__(self,pipe,name):self.pipe=pipe;self.name=name;self.replan_steps=8
 def action(self,current,seed):
  self.pipe.send(('action',current,seed));kind,value=self.pipe.recv();assert kind=='actions';return value

def render_server(pipe,suite,root,name):
 try:
  from simulator_logging import prepare_simulator_logging
  prepare_simulator_logging(Path(root))
  os.environ['MUJOCO_GL']='egl';os.environ['PYOPENGL_PLATFORM']='egl'
  if suite=='clean':
   os.environ['LIBERO_CONFIG_PATH']=str(ROOT/'phase1/configs/libero');sys.path.insert(0,str(ROOT/'phase1/vendor/LIBERO'))
  else:
   os.environ['LIBERO_CONFIG_PATH']=str(ROOT/'alignment/configs/libero_plus');sys.path.insert(0,str(ROOT/'alignment/vendor/LIBERO-plus'))
  from bind_egl_cuda import bind_egl_to_current_cuda
  bind_egl_to_current_cuda(Path(root)/'binding')
  torch.set_num_threads(8)
  if suite=='clean':
   from run_diagnostic import rollout
  else:
   from evaluate_plus import run
  while True:
   message=pipe.recv()
   if message[0]=='stop':return
   _,spec,dest=message;dest=Path(dest);dest.mkdir(parents=True,exist_ok=True);proxy=Proxy(pipe,name)
   if suite=='clean':
    from libero.libero import benchmark
    bench=benchmark.get_benchmark_dict()['libero_10']();task=next(bench.get_task(i) for i in range(bench.n_tasks) if bench.get_task(i).name==spec['base_task_name'])
    result=rollout(proxy,task.language,dest,initialization_seed=7,init_state_id=spec['init_state_id'],record_video=True)
   else:result=run(proxy,spec,dest,record_video=True)
   pipe.send(('result',result))
 except Exception:pipe.send(('error',traceback.format_exc()))
 finally:pipe.close()

class Policy:
 replan_steps=8
 def __init__(self,runtime):self.runtime=runtime;self.name=runtime.mode;self.calls=0;self.latencies=[]
 def reset(self):
  self.calls=0
  cleared=len(self.runtime.reference_cache) if hasattr(self.runtime,'reference_cache') else 0
  if hasattr(self.runtime,'reference_cache'):self.runtime.reference_cache.clear()
  np.random.seed(7);torch.manual_seed(7);torch.cuda.manual_seed_all(7)
  return {'counter':0,'action_chunk_index':0,'reference_cache_entries_after':0,'entries_cleared':cleared,'RNG_seed':7,'immutable_prompt_cache':'keyed by instruction and frozen text weights; reused, never future-dependent'}
 def action(self,current,seed):
  assert seed==7
  torch.cuda.synchronize();start=time.perf_counter();value=self.runtime.predict_action(current,seed+self.calls);torch.cuda.synchronize()
  self.latencies.append(time.perf_counter()-start);self.calls+=1;return value

def run_trial(policy,process,pipe,spec,dest):
 reset=policy.reset();write(dest/'reset.json',reset);assert policy.calls==0
 pipe.send(('trial',spec,str(dest)));last=time.monotonic();calls=0
 while True:
  if pipe.poll(.25):
   message=pipe.recv()
   if message[0]=='action':
    current,seed=message[1:];assert policy.calls==calls and seed==7
    value=policy.action(current,seed);assert np.isfinite(value).all() and value.shape==(8,7)
    with (dest/'action_trace.jsonl').open('a') as out:out.write(json.dumps({'chunk':calls,'counter_before':calls,'video_seed':7+calls,'action_seed':8+calls,'shape':[8,7],'all_finite':True,'action_sha256':hashlib.sha256(value.tobytes()).hexdigest()})+'\n')
    pipe.send(('actions',value));calls+=1;last=time.monotonic()
   elif message[0]=='result':
    result=message[1];assert calls==(result['steps']+7)//8
    result['reset_and_all_chunk_seeds_verified']=True;result['persistent_renderer_process']=True
    write(dest/'metadata.json',result);return result
   elif message[0]=='error':raise RuntimeError(message[1])
  if not process.is_alive():raise RuntimeError('Renderer exited without outcome')
  if time.monotonic()-last>180:raise TimeoutError('No progress180s; infrastructure error, no policy outcome imputed')

def main():
 p=argparse.ArgumentParser();p.add_argument('--mode',default='frozen_video_baseline');p.add_argument('--checkpoint');p.add_argument('--v2-interface',action='store_true');p.add_argument('--smoke',action='store_true');p.add_argument('--run-label',default='development');args=p.parse_args()
 out=BASE/'outputs/evaluation'/args.mode/args.run_label;out.mkdir(parents=True,exist_ok=True)
 assert not (out/'status.json').exists(),'Do not overwrite an evaluation attempt'
 status={'status':'running','job_id':os.environ.get('SLURM_JOB_ID'),'mode':args.mode,'role':'exposed development, NOT final','results':[]};write(out/'status.json',status)
 try:
  torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
  if args.v2_interface:
   assert args.mode=='frozen_video_baseline' and not args.checkpoint
   runtime=CosmosRuntime(out,args.mode,action_update='lora',seed=0);runtime.reference_cache={}
  else:runtime=setup(args.mode,out,0,inference=True)
  if args.checkpoint:
   checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=False);assert checkpoint['identity']==freeze_identity(runtime)
   own=dict(runtime.model.named_parameters())
   expected={n for n,p0 in own.items() if p0.requires_grad or n.startswith('svam_decouplers.')}
   assert set(checkpoint['parameters'])==expected,'Inference delta parameter coverage mismatch'
   with torch.no_grad():
    for n,p0 in checkpoint['parameters'].items():assert own[n].shape==p0.shape;own[n].copy_(p0.to(own[n].device))
   status['checkpoint_sha256']=hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest();status['checkpoint_step']=checkpoint['step']
  for name in ['agra_projector','robust_alignment_head']:
   if hasattr(runtime.model,name):delattr(runtime.model,name)
  runtime.model.eval().requires_grad_(False);policy=Policy(runtime);status['GPU']=torch.cuda.get_device_name()
  from isolated_render import test_ipc_equivalence
  test_ipc_equivalence(policy,out)
  protocol=json.loads((ROOT/'development_protocol_v3.json').read_text());context=multiprocessing.get_context('spawn')
  specs={'clean':protocol['clean'][:2] if args.smoke else protocol['clean'],'plus':[protocol['plus'][i] for i in ([0,5] if args.smoke else [3*t+t%3 for t in range(10)])]}
  for suite,items in specs.items():
   root=out/suite;root.mkdir(exist_ok=True);parent,child=context.Pipe();process=context.Process(target=render_server,args=(child,suite,str(root),args.mode));process.start();child.close()
   try:
    for i,spec in enumerate(items):
     dest=root/f'case{i:03d}';dest.mkdir(exist_ok=True);result=run_trial(policy,process,parent,spec,dest)
     result['base_task_name']=spec['base_task_name'];result['suite_v3']=suite;status['results'].append(result);write(out/'status.json',status)
     print(json.dumps({'suite':suite,'case':i,'status':result['status'],'success':result['success']}),flush=True)
   finally:
    if process.is_alive():parent.send(('stop',));process.join(5)
    if process.is_alive():process.terminate();process.join(5)
    parent.close()
  status['status']='completed';status['neural_chunk_latency_seconds']={'median':float(np.median(policy.latencies)),'count':len(policy.latencies),'includes_current_teachers':args.mode.startswith('svam_'),'excludes_IPC_rendering_and_setup':True}
 except Exception:status['status']='infrastructure_error';status['error']=traceback.format_exc();raise
 finally:write(out/'status.json',status)
if __name__=='__main__':main()
