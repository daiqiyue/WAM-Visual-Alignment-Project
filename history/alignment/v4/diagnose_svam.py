"""Future-only scale-matched interventions, distinct from prior whole-branch wiring."""
from .common import *
from .model_tools import *
from src.svam import video_to_rgb_grid
import time,traceback

def match_scale(source,reference):
 dims=(-2,-1);return source*(reference.square().mean(dims,keepdim=True).sqrt()/source.square().mean(dims,keepdim=True).sqrt().clamp_min(1e-8))

def main():
 out=BASE/'outputs/diagnostics/svam_cosmos'/os.environ['SLURM_JOB_ID'];out.mkdir(parents=True,exist_ok=True);status={'status':'running','job_id':os.environ['SLURM_JOB_ID'],'samples':0};write(out/'status.json',status);started=time.perf_counter()
 try:
  runtime,checkpoint=load_runtime('svam_cosmos',out);data,specs=data_items('validation');rows=[];gradients=[]
  for i,spec in enumerate(specs):
   item=data.at(spec);seed=9700+i
   with torch.no_grad():
    f,_=runtime.action_conditioning_pass(item['current'],seed);original=f[17];refs=runtime.svam_reference_features(item['current']);pred=runtime.model.svam_decouplers(original,refs);fusion=runtime.model.svam_fusion;intact_memory=fusion(original,pred);intact=action(runtime,intact_memory,item['current'],seed)
    if i==0:assert np.array_equal(intact['physical'],runtime.predict_action(item['current'],seed))
    weight=fusion.context.weight;spatial=video_to_rgb_grid(original.float());contributions={'raw_video':F.linear(spatial,weight[:,:2048]),'predicted_semantic':F.linear(pred['semantic'],weight[:,2048:2816]),'predicted_geometry':F.linear(pred['geometry'],weight[:,2816:])}
    row={'sample':item['key'],'fusion_residual_to_raw_RMS_ratio':float((intact_memory-original).square().mean().sqrt()/original.float().square().mean().sqrt()),'context_input_contribution_RMS':{k:float(v.square().mean().sqrt()) for k,v in contributions.items()},'context_weight_block_Frobenius':{'raw_video':float(weight[:,:2048].norm()),'semantic':float(weight[:,2048:2816].norm()),'geometry':float(weight[:,2816:].norm())},'representation_redundancy':{},'future_only_interventions':[]}
    for branch in ['semantic','geometry']:
     x=pred[branch][:,1:];current=refs[branch].expand_as(x);own_current=pred[branch][:,:1].expand_as(x)
     row['representation_redundancy'][branch]={'predicted_future_vs_online_current_cosine':float(F.cosine_similarity(x,current,dim=-1).mean()),'predicted_future_vs_predicted_current_cosine':float(F.cosine_similarity(x,own_current,dim=-1).mean()),'future_time_std_RMS':float(x.std(dim=1).square().mean().sqrt()),'future_RMS':float(x.square().mean().sqrt()),'online_current_RMS':float(current.square().mean().sqrt())}
     for name,replacement in [('repeat_predicted_current',own_current),('repeat_online_current',current),('reverse_future_time',x.flip(1))]:
      changed={k:v.clone() for k,v in pred.items()};changed[branch][:,1:]=match_scale(replacement,x)
      assert torch.equal(changed[branch][:,:1],pred[branch][:,:1]);other='geometry' if branch=='semantic' else 'semantic';assert torch.equal(changed[other],pred[other])
      value=action(runtime,fusion(original,changed),item['current'],seed);row['future_only_interventions'].append({'branch':branch,'replacement':name,'matched_future_RMS_per_time_view':True,'current_prediction_other_branch_and_raw_video_unchanged':True,**differences(intact,value)})
    rows.append(row)
   if i in [0,5,10,15]:
    raw=original.detach().float();leaves={k:v.detach().float().requires_grad_(True) for k,v in pred.items()};condition=fusion(raw,leaves);torch.manual_seed(9800+i);torch.cuda.manual_seed_all(9800+i);loss=runtime.action_loss(condition,item);g=torch.autograd.grad(loss,[leaves['semantic'],leaves['geometry']]);entry={'sample':item['key'],'source':'fixed-noise action FM loss; diagnostic branch gradients, no optimizer update','raw_video_gradient':'not computed: raw video remains frozen as in S-VAM; avoids introducing nondeterministic bilinear-resize backward; raw context contribution measured separately'}
    for branch,v,grad in zip(['semantic','geometry'],[leaves['semantic'],leaves['geometry']],g):
     entry[branch]={'current_grad_RMS':float(grad[:,:1].square().mean().sqrt()),'future_grad_RMS':float(grad[:,1:].square().mean().sqrt()),'current_gradient_times_input_L2':float((grad[:,:1]*v[:,:1]).norm()),'future_gradient_times_input_L2':float((grad[:,1:]*v[:,1:]).norm())}
    gradients.append(entry);del g,raw,leaves,condition,loss
   status['samples']=len(rows);write(out/'status.json',status)
  write(out/'result.json',{'status':'completed','checkpoint':checkpoint,'job_id':os.environ['SLURM_JOB_ID'],'samples':rows,'gradients':gradients,'source_separation':'raw video; online current references inside decoder; predicted semantic current/future; predicted geometry current/future','teacher_targets_remain_self_generated_v3_no_GT_substitution':True,'current_refs_are_online_not_independent_direct_fusion_input':True,'intervention_changes_not_control_benefits':True,'seconds':time.perf_counter()-started});verify_v3();status.update(status='completed');print('S-VAM future-only diagnostic complete',len(rows),flush=True)
 except Exception:status.update(status='failed',error=traceback.format_exc());raise
 finally:write(out/'status.json',status)
if __name__=='__main__':main()
