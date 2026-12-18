"""Supplementary per-objective, per-module gradient and actual-update evidence."""
from .common import *
import argparse
import torch
from .methods import setup as common_setup,supervised
from .data import ExpandedWindows
from .engine import optimizer_for

def group(name):
 if name.startswith('svam_decouplers.'):return 'decouplers'
 if name.startswith('svam_fusion.'):return 'fusion'
 if name.startswith('robust_queries.'):return 'queries'
 if name.startswith('robust_alignment_head.'):return 'query_prediction_head'
 if name.startswith('agra_projector.'):return 'projector'
 if name.startswith('action_model.'):return 'action_LoRA'
 return 'video_LoRA'

def main():
 p=argparse.ArgumentParser();p.add_argument('--mode',required=True);p.add_argument('--decoupler');args=p.parse_args()
 out=BASE/'outputs/component_gradients'/args.mode;out.mkdir(parents=True,exist_ok=True)
 torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.manual_seed(0);torch.cuda.manual_seed_all(0)
 if args.mode.startswith('svam_'):
  from .svam_factory import setup
 else:setup=common_setup
 runtime=setup(args.mode,out,0,args.decoupler);data=ExpandedWindows('train');item=data.get(0)
 # Match engine.update: the shared extractor deliberately detaches in eval mode.
 runtime.model.action_model.train();runtime.e.transformer.train(runtime.video_trainable)
 if hasattr(runtime.model,'svam_fusion'):runtime.model.svam_fusion.train()
 parameters=[(n,p0) for n,p0 in runtime.model.named_parameters() if p0.requires_grad]
 target=runtime.teacher.targets(item,data) if runtime.mode in ['agra_cosmos','robustwam_cosmos'] else None
 f,_=runtime.action_conditioning_pass(item['current'],100000,layers=(8,17) if args.mode=='agra_cosmos' else (17,))
 torch.manual_seed(500000);torch.cuda.manual_seed_all(500000);action=runtime.action_loss(runtime.policy_features(f[17],item['current']),item)
 alignment=supervised(runtime,f,item,target)*.1 if target is not None else action.new_zeros(())
 losses={'action':action,'weighted_alignment':alignment};report={}
 def measure(label,loss):
  grads=torch.autograd.grad(loss,[p0 for _,p0 in parameters],retain_graph=True,allow_unused=True) if loss.requires_grad else [None]*len(parameters)
  result={}
  for (name,param),gradient in zip(parameters,grads):
   bucket=result.setdefault(group(name),{'trainable_parameters':0,'nonzero_gradient_tensors':0,'squared_gradient_norm':0.0})
   bucket['trainable_parameters']+=param.numel()
   if gradient is not None:bucket['nonzero_gradient_tensors']+=int(bool(gradient.count_nonzero()));bucket['squared_gradient_norm']+=float(gradient.float().square().sum())
  for bucket in result.values():bucket['gradient_norm']=bucket.pop('squared_gradient_norm')**.5
  report[label]=result
 for label,loss in losses.items():measure(label,loss)
 optimizer=optimizer_for(runtime);optimizer.zero_grad(set_to_none=True);(action+alignment).backward()
 if runtime.video_trainable:
  video=runtime.video_training_pass(item['current'],item['future_rgb'],110000);measure('video',video);video.backward()
 else:report['video']={'skipped':'video backbone frozen by this setting'}
 assert all(p0.grad is None for p0 in runtime.model.parameters() if not p0.requires_grad)
 before={n:p0.detach().clone() for n,p0 in parameters};torch.nn.utils.clip_grad_norm_([p0 for _,p0 in parameters],1);optimizer.step()
 changes={}
 for name,param in parameters:
  bucket=changes.setdefault(group(name),{'changed_tensors':0,'max_abs_update':0.0});difference=float((param-before[name]).abs().max());bucket['changed_tensors']+=int(difference>0);bucket['max_abs_update']=max(bucket['max_abs_update'],difference)
 report['actual_optimizer_update']=changes
 report['frozen_decoupler_gradients_absent']=all(p0.grad is None for n,p0 in runtime.model.named_parameters() if n.startswith('svam_decouplers.'))
 report['teacher_gradients_absent']=all(p0.grad is None for p0 in runtime.teacher.model.parameters()) if runtime.mode in ['agra_cosmos','robustwam_cosmos'] else 'current encoders use no_grad; decoder frozen'
 report['mode']=args.mode;report['job_id']=os.environ.get('SLURM_JOB_ID');report['passed']=True
 if runtime.video_trainable:
  assert report['action']['video_LoRA']['gradient_norm']>0 and report['video']['video_LoRA']['gradient_norm']>0
 if args.mode in ['agra_cosmos','robustwam_cosmos']:assert report['weighted_alignment']['video_LoRA']['gradient_norm']>0
 if args.mode=='robustwam_cosmos':assert report['action']['queries']['gradient_norm']>0 and report['weighted_alignment']['queries']['gradient_norm']>0
 write(out/'gradients.json',report);print(json.dumps(report,indent=2))
if __name__=='__main__':main()
