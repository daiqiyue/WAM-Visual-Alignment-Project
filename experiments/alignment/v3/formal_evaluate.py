"""Same tested simulator/policy protocol, locked formal cases, explicit resume.

Development smoke never evaluates new final cases. Full evaluation is gated on
all formal training being complete; protocol/source/checkpoint changes reject resume.
"""
from .common import *
import argparse,multiprocessing,time,traceback
import numpy as np
import torch
from .methods import setup as common_setup,freeze_identity
from .evaluate import Policy,run_trial
from .formal_render import render_server

def main():
 p=argparse.ArgumentParser();p.add_argument('--mode',required=True);p.add_argument('--training-seed',type=int,default=0);p.add_argument('--checkpoint',required=True);p.add_argument('--development-smoke',action='store_true');p.add_argument('--C0-reference',action='store_true');p.add_argument('--resume',action='store_true');p.add_argument('--run-label',default='attempt0');args=p.parse_args()
 config=json.loads((ROOT/'formal_config_v3.json').read_text())
 protocol=json.loads((ROOT/('development_protocol_v3.json' if args.development_smoke else 'final_protocol_v3.json')).read_text());assert digest({k:v for k,v in protocol.items() if k!='identity_sha256'})==protocol['identity_sha256']
 if not args.development_smoke:assert protocol['identity_sha256']==config['final_protocol']
 if not args.development_smoke:
  assert (ROOT/'formal_training_complete_v3.json').exists(),'Do not read final outcomes during formal training'
  evaluation_lock=json.loads((ROOT/'formal_evaluator_lock_v3.json').read_text());assert evaluation_lock['formal_config']==config['identity_sha256']
  for name,expected in evaluation_lock['source_sha256'].items():assert hashlib.sha256((BASE/name).read_bytes()).hexdigest()==expected,'Locked evaluator changed'
  for name,expected in config['source_sha256'].items():assert hashlib.sha256((BASE/name).read_bytes()).hexdigest()==expected,'Locked policy/trainer source changed'
 role='exposed_development_smoke_only' if args.development_smoke else 'locked_final_Long_visual_subset'
 mode_label='C0_reference' if args.C0_reference else args.mode
 if args.C0_reference:assert args.mode=='frozen_video_baseline' and args.training_seed==0
 root='formal_evaluator_smoke' if args.development_smoke else 'formal_evaluation'
 out=BASE/'outputs'/root/mode_label/f'seed{args.training_seed}'/args.run_label;out.mkdir(parents=True,exist_ok=True)
 old=json.loads((out/'status.json').read_text()) if (out/'status.json').exists() else None
 assert old is None or args.resume,'Existing attempt requires explicit resume'
 torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
 sources={str(x.relative_to(ROOT)):hashlib.sha256(x.read_bytes()).hexdigest() for x in [Path(__file__),BASE/'evaluate.py',BASE/'formal_render.py',ROOT/'phase1/scripts/run_diagnostic.py',ROOT/'alignment/scripts/evaluate_plus.py',ROOT/'alignment/scripts/bind_egl_cuda.py']}
 checkpoint_sha=hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest()
 if not args.development_smoke:
  gate=json.loads((ROOT/'formal_training_complete_v3.json').read_text());assert gate['all21_completed'] and gate['formal_config']==config['identity_sha256']
  if args.C0_reference:expected_sha=hashlib.sha256((ROOT/gate['C0_reference_checkpoint']).read_bytes()).hexdigest()
  else:expected_sha=next(r['sha256'] for r in gate['models'] if r['mode']==args.mode and r['training_seed']==args.training_seed)
  assert checkpoint_sha==expected_sha,'Wrong formal checkpoint'
 contract={'role':role,'mode':args.mode,'training_seed':args.training_seed,'checkpoint_sha256':checkpoint_sha,'formal_config':config['identity_sha256'],'protocol_identity':protocol['identity_sha256'],'sources':sources}
 if old:assert old['contract']==contract,'No protocol/source/checkpoint changes across resume'
 status={'status':'running','job_id':os.environ.get('SLURM_JOB_ID'),'contract':contract,'results':[],'role':role};write(out/'status.json',status)
 try:
  if args.mode.startswith('svam_'):
   from .svam_factory import setup
  else:setup=common_setup
  runtime=setup(args.mode,out,args.training_seed,inference=True);payload=torch.load(args.checkpoint,map_location='cpu',weights_only=False);assert payload['identity']==freeze_identity(runtime)
  if args.C0_reference:assert payload['step']==0
  else:assert payload['step']==config['fixed_checkpoint_steps'][args.mode] or args.development_smoke
  own=dict(runtime.model.named_parameters());expected={n for n,p0 in own.items() if p0.requires_grad or n.startswith('svam_decouplers.')};assert set(payload['parameters'])==expected
  with torch.no_grad():
   for n,value in payload['parameters'].items():own[n].copy_(value.to(own[n].device))
  for name in ['agra_projector','robust_alignment_head']:
   if hasattr(runtime.model,name):delattr(runtime.model,name)
  runtime.model.eval().requires_grad_(False);policy=Policy(runtime);status['GPU']=torch.cuda.get_device_name();assert 'H100' in status['GPU'],'Formal inference hardware is locked to H100'
  from isolated_render import test_ipc_equivalence
  test_ipc_equivalence(policy,out);policy.latencies.clear()
  status['protocol_identity']=protocol['identity_sha256']
  specs={'clean':protocol['clean'][:2] if args.development_smoke else protocol['clean'],'plus':[protocol['plus'][i] for i in [0,5]] if args.development_smoke else protocol['plus']}
  if not args.development_smoke:assert len(specs['clean'])==60 and len(specs['plus'])==89
  context=multiprocessing.get_context('spawn')
  for suite,items in specs.items():
   folder=out/suite;folder.mkdir(exist_ok=True);parent,child=context.Pipe();process=context.Process(target=render_server,args=(child,suite,str(folder),runtime.mode));process.start();child.close()
   try:
    for i,spec in enumerate(items):
     dest=folder/f'case{i:03d}';dest.mkdir(exist_ok=True);metadata=dest/'metadata.json'
     if old and metadata.exists() and json.loads(metadata.read_text()).get('status')=='completed':
      result=json.loads(metadata.read_text());assert result['reset_and_all_chunk_seeds_verified'] and result['base_task_name']==spec['base_task_name']
      trace=[json.loads(line) for line in (dest/'action_trace.jsonl').read_text().splitlines()];assert len(trace)==(result['steps']+7)//8;assert all(r['chunk']==j and r['video_seed']==7+j and r['action_seed']==8+j for j,r in enumerate(trace))
     else:
      # Incomplete cases are archived intact before repeating the whole trial.
      if any(dest.iterdir()):
       archived=dest.with_name(dest.name+'_incomplete_'+str(int(time.time())));dest.rename(archived);dest.mkdir()
      result=run_trial(policy,process,parent,spec,dest);result.update(base_task_name=spec['base_task_name'],suite_v3=suite)
      if suite=='clean':result['clean_role']=spec.get('role','new_initialization' if spec['init_state_id']>=2 else 'exposed_paired_reference')
      write(metadata,result)
     status['results'].append(result);write(out/'status.json',status);print(json.dumps({'suite':suite,'case':i,'success':result['success'],'role':role}),flush=True)
   finally:
    if process.is_alive():parent.send(('stop',));process.join(5)
    if process.is_alive():process.terminate();process.join(5)
    parent.close()
  status.update(status='completed',checkpoint_step=payload['step'],neural_chunk_latency_seconds={'median':float(np.median(policy.latencies)) if policy.latencies else None,'chunks_this_segment':len(policy.latencies),'includes_current_teachers':args.mode.startswith('svam_'),'excludes_IPC_equivalence_and_rendering':True},peak_allocated_bytes=torch.cuda.max_memory_allocated())
 except Exception:status.update(status='infrastructure_error',error=traceback.format_exc());raise
 finally:write(out/'status.json',status)
if __name__=='__main__':main()
