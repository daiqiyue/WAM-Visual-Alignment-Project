from .common import *
from .model_tools import *
import argparse,time,traceback

def main():
 p=argparse.ArgumentParser();p.add_argument('--mode',required=True,choices=['agra_cosmos','continued_baseline','frozen_video_baseline']);args=p.parse_args();out=BASE/'outputs/diagnostics'/args.mode/os.environ['SLURM_JOB_ID'];out.mkdir(parents=True,exist_ok=True)
 status={'status':'running','job_id':os.environ['SLURM_JOB_ID'],'mode':args.mode,'new_policy_training':False,'cases':[]};write(out/'status.json',status);started=time.perf_counter()
 try:
  runtime,checkpoint=load_runtime(args.mode,out);teacher=DiagnosticTeacher('patch');paired=json.loads((BASE/'outputs/replay_pairs/status.json').read_text());assert paired['status']=='completed'
  rows=[]
  with torch.no_grad():
   for i,spec in enumerate(paired['cases']):
    if not spec['valid_same_state_pair']:continue
    arrays=np.load(ROOT/spec['npz']);current=[current_from_pair(arrays,key) for key in ['clean','perturbed']];seed=9100+i;features=[runtime.action_conditioning_pass(c,seed,layers=(8,17))[0] for c in current];actions=[action(runtime,f[17],c,seed) for f,c in zip(features,current)]
    if i==0:assert np.array_equal(actions[0]['physical'],runtime.predict_action(current[0],seed)),'Diagnostic action adapter deviates from deployed action'
    tg=[]
    for key in ['clean','perturbed']:
     rgb=arrays[key+'_rgb'][[0,1]].reshape(-1,256,256,3);t=teacher.extract(rgb).reshape(2,2,14,14,768);tg.append(torch.cat([t[:,0],t[:,1]],dim=2).reshape(1,784,768))
    rows.append({'pair_id':spec['pair_id'],'task_index':spec['task_index'],'category':spec['category'],'same_state_verified':True,'p8':feature_difference(features[0][8],features[1][8]),'p17':feature_difference(features[0][17],features[1][17]),'teacher':feature_difference(tg[0],tg[1]),'action_change':differences(*actions),'future_from_noise':True,'diagnostic_only_no_rollout':True})
    status['cases'].append(spec['pair_id']);write(out/'status.json',status)
  data,specs=data_items('validation');natural=[]
  if args.mode=='agra_cosmos':
   with torch.no_grad():
    for i,spec in enumerate(specs):
     item=data.at(spec);f,_=runtime.action_conditioning_pass(item['current'],9200+i,layers=(8,17));target=teacher.targets(item,data,[0,2]);pred=runtime.model.agra_projector(f[8]);copy=target.clone();copy[:,392:]=target[:,:392]
     natural.append({'sample':item['key'],'projector_vs_target':feature_difference(target,pred),'repeat_current_vs_future':feature_difference(target,copy),'scope':'projector diagnostic only; policy uses raw post8->post17','actual_action_representation_is_trainable_video_LoRA':True})
  gradients=[]
  if args.mode=='agra_cosmos':
   train,ss=data_items('train');video=[p for n,p in runtime.e.transformer.named_parameters() if 'lora_' in n]
   for q in video:q.requires_grad_(True)
   runtime.e.transformer.train()
   from torch.nn import functional as F
   for i,spec in enumerate(ss[::10][:4]):
    item=train.at(spec);target=teacher.targets(item,train,[0,2]);f,_=runtime.action_conditioning_pass(item['current'],9300+i,layers=(8,17));cos=F.cosine_similarity(runtime.model.agra_projector(f[8]),target,dim=-1);l0=(1-cos[:,:392]).mean();l1=(1-cos[:,392:]).mean()
    torch.manual_seed(9400+i);torch.cuda.manual_seed_all(9400+i);la=runtime.action_loss(f[17],item)
    gs=[]
    for loss in [la,l0,l1]:
     g=torch.autograd.grad(loss,video,retain_graph=True,allow_unused=True);gs.append(torch.cat([(x if x is not None else torch.zeros_like(p)).reshape(-1) for p,x in zip(video,g)]))
    gradients.append({'sample':item['key'],'loss_current':float(l0),'loss_future':float(l1),'normalization':'each group mean over392 valid tokens; full original loss=(current+future)/2','action_gradient_norm':float(gs[0].norm()),'current_alignment_gradient_norm':float(gs[1].norm()),'future_alignment_gradient_norm':float(gs[2].norm()),'current_action_gradient_cosine':float(F.cosine_similarity(gs[0],gs[1],dim=0)),'future_action_gradient_cosine':float(F.cosine_similarity(gs[0],gs[2],dim=0)),'current_future_gradient_cosine':float(F.cosine_similarity(gs[1],gs[2],dim=0)),'no_optimizer_or_weight_update':True})
    del gs,f,la,l0,l1,cos
   runtime.e.transformer.eval()
  result={'status':'completed','mode':args.mode,'checkpoint':checkpoint,'job_id':os.environ['SLURM_JOB_ID'],'paired_inputs':rows,'AGRA_teacher_readout':natural,'AGRA_group_gradients':gradients,'model_seed':0,'final_cases_not_used_in_model_diagnostic':True,'seconds':time.perf_counter()-started,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'no_control_benefit_claim_from_invariance':True};write(out/'result.json',result);verify_v3();status.update(status='completed',seconds=result['seconds']);print('Completed',args.mode,len(rows),'same-state pairs',flush=True)
 except Exception:status.update(status='failed',error=traceback.format_exc());raise
 finally:write(out/'status.json',status)
if __name__=='__main__':main()
