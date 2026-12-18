from .common import *
import argparse,traceback,random
import numpy as np
import torch
from .data import ExpandedWindows
from .methods import setup
from .engine import update,optimizer_for,supervised,validate
from .checkpoint import save,load

@torch.no_grad()
def fit_metrics(runtime,data,items):
 runtime.model.eval();rows=[]
 for i,item in enumerate(items):
  features,_=runtime.action_conditioning_pass(item['current'],100000+i,layers=(8,17) if runtime.mode=='agra_cosmos' else (17,))
  torch.manual_seed(500000+i);torch.cuda.manual_seed_all(500000+i)
  loss=runtime.action_loss(runtime.policy_features(features[17],item['current']),item)
  alignment=None
  if runtime.mode in ['agra_cosmos','robustwam_cosmos']:
   target=runtime.teacher.targets(item,data);alignment=float(supervised(runtime,features,item,target))
  rows.append({'sample':item['key'],'action_loss':float(loss),'alignment_loss':alignment})
 return {'action_loss':sum(r['action_loss'] for r in rows)/len(rows),'alignment_loss':None if rows[0]['alignment_loss'] is None else sum(r['alignment_loss'] for r in rows)/len(rows),'samples':rows}

def main():
 p=argparse.ArgumentParser();p.add_argument('--mode',required=True);p.add_argument('--fit-updates',type=int,default=128);p.add_argument('--weight',type=float,default=.1);p.add_argument('--decoupler');args=p.parse_args()
 out=BASE/'outputs/correctness'/args.mode/f'lambda{args.weight:g}';out.mkdir(parents=True,exist_ok=True)
 status={'status':'running','job_id':os.environ.get('SLURM_JOB_ID'),'mode':args.mode,'fit_updates':0};write(out/'status.json',status)
 try:
  assert json.loads((BASE/'outputs/interface_audit/status.json').read_text())['status']=='completed','Native interface gate not passed'
  torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
  random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.cuda.manual_seed_all(0)
  runtime=setup(args.mode,out,0,args.decoupler);data=ExpandedWindows('train');items=[data.get(i) for i in range(4)];item=items[0]
  with torch.no_grad():
   f,mapping=runtime.action_conditioning_pass(item['current'],81,layers=(8,17));a=runtime.predict_action(item['current'],81)
   changed={**item,'future_rgb':255-item['future_rgb']};g,_=runtime.action_conditioning_pass(changed['current'],81,layers=(8,17));b=runtime.predict_action(changed['current'],81)
   assert torch.equal(f[17],g[17]) and np.array_equal(a,b)
   report={'GT_replacement_features_and_actions_exactly_unchanged':True,'mapping':mapping,'source':'future supervision dictionary replaced; public action interface accepts CurrentObservation only','frozen_parameters_receive_no_grad':True}
   if args.mode.startswith('svam_'):
    ref=runtime.svam_reference_features(item['current']);pred=runtime.model.svam_decouplers(f[17],ref);fusion=runtime.model.svam_fusion(f[17],pred);assert torch.equal(fusion,f[17].float());report['fusion_exact_identity_initialization']=True
   if args.mode.startswith('robustwam_'):
    q=runtime.model.robust_queries;report['positions']=q.metadata.copy();assert q.metadata['query_positions']==[1,1,3,3,5,5,7,7]
    q.enabled=False;without=runtime.predict_action(item['current'],81);q.enabled=True
    report['query_ablation_action_max_abs']=float(np.max(np.abs(a-without)));assert report['query_ablation_action_max_abs']>0
    head=runtime.model.robust_alignment_head;del runtime.model.robust_alignment_head
    assert np.array_equal(a,runtime.predict_action(item['current'],81));runtime.model.robust_alignment_head=head
    report['discard_training_head_preserves_actions']=True
   if args.mode=='agra_cosmos':
    projector=runtime.model.agra_projector;del runtime.model.agra_projector
    assert np.array_equal(a,runtime.predict_action(item['current'],81));runtime.model.agra_projector=projector
    report['discard_projector_preserves_actions']=True
  optimizer=optimizer_for(runtime)
  save(out/'initial_C0.pt',runtime,optimizer,0)
  before=fit_metrics(runtime,data,items);write(out/'fit_initial.json',before)
  if args.mode=='agra_cosmos':
   write(out/'validation_initial.json',validate(runtime,ExpandedWindows('validation')))
  for i in range(args.fit_updates):
   row=update(runtime,data,items[i%4],i%4,optimizer,args.weight,gradient_diagnostic=(i==0))
   assert all(p.grad is None for p in runtime.model.parameters() if not p.requires_grad)
   if runtime.mode in ['agra_cosmos','robustwam_cosmos']:assert all(p.grad is None for p in runtime.teacher.model.parameters())
   row['fit_step']=i+1
   with (out/'fit_updates.jsonl').open('a') as stream:stream.write(json.dumps(row)+'\n')
   if i==0:report['separate_gradients_and_changed_parameters']=row['diagnostics']
   status['fit_updates']=i+1
   if (i+1)%32==0:write(out/'status.json',status)
  after=fit_metrics(runtime,data,items)
  report['small_sample_fit']={'initial':before,'final':after,'action_improved':after['action_loss']<before['action_loss'],'alignment_improved':after['alignment_loss'] is None or after['alignment_loss']<before['alignment_loss']}
  assert report['small_sample_fit']['action_improved'],'Action small-sample objective did not improve; do not enlarge training'
  assert report['small_sample_fit']['alignment_improved'],'Teacher objective did not improve'
  save(out/'fit_checkpoint.pt',runtime,optimizer,args.fit_updates)
  action_before=runtime.predict_action(item['current'],81)
  expected=update(runtime,data,items[0],0,optimizer,args.weight)
  parameters={n:p.detach().clone() for n,p in runtime.model.named_parameters() if p.requires_grad}
  load(out/'fit_checkpoint.pt',runtime,optimizer)
  assert np.array_equal(action_before,runtime.predict_action(item['current'],81))
  actual=update(runtime,data,items[0],0,optimizer,args.weight)
  error=max(float((p-parameters[n]).abs().max()) for n,p in runtime.model.named_parameters() if p.requires_grad)
  assert error==0 and actual['action_loss']==expected['action_loss']
  report['resume']={'parameter_max_abs_difference':error,'loss_abs_difference':0,'actions_exact_after_load':True}
  load(out/'fit_checkpoint.pt',runtime,optimizer);runtime.model.eval()
  if args.mode=='agra_cosmos':
   report['post_fit_validation']=validate(runtime,ExpandedWindows('validation'))
  changed_action=runtime.predict_action(item['current'],81);report['actual_fit_action_change']=float(np.max(np.abs(a-changed_action)))
  if args.mode.startswith('svam_'):
   original_adapt=runtime.adapt_policy_features;ablations=[]
   for sample_index,probe in enumerate(items):
    baseline=runtime.predict_action(probe['current'],81+sample_index)
    for branch in ['semantic','geometry','both']:
     def ablate(features,current,branch=branch):
      with torch.no_grad():pred=runtime.model.svam_decouplers(features,runtime.svam_reference_features(current))
      pred={k:torch.zeros_like(v) if branch in [k,'both'] else v for k,v in pred.items()}
      return runtime.model.svam_fusion(features,pred)
     runtime.adapt_policy_features=ablate
     altered=runtime.predict_action(probe['current'],81+sample_index)
     ablations.append({'sample':probe['key'],'branch':branch,'physical_action_max_abs':float(np.max(np.abs(baseline-altered)))})
     runtime.adapt_policy_features=original_adapt
   report['representation_branch_ablations']=ablations
   report['fusion_output_weight_norm']=float(runtime.model.svam_fusion.output.weight.norm())
   report['representation_branch_changes_actual_actions']=any(r['physical_action_max_abs']>0 for r in ablations)
   assert report['representation_branch_changes_actual_actions'],'S-VAM representation branch not used by actual actions after fit'
  write(out/'tests.json',report)
  status['status']='completed';status['all_required_checks_passed']=True
 except Exception:
  status['status']='failed';status['error']=traceback.format_exc();raise
 finally:write(out/'status.json',status)
if __name__=='__main__':main()
