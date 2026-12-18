"""Separate action noise time, query information, prediction head and input trajectory."""
from .common import *
from .model_tools import *
import time,traceback

def step(runtime,memory,state,trajectory,t):
 head=runtime.model.action_model;ts=torch.full((1,),int(t*head.num_timestep_buckets),device='cuda');features=head.action_encoder(trajectory,ts)
 if head.config.add_pos_embed:features=features+head.position_embedding(torch.arange(8,device='cuda')).unsqueeze(0)
 embedded=torch.cat([head.state_encoder(state),features],dim=1);output=head.model(hidden_states=embedded,encoder_hidden_states=memory,timestep=ts);queries=runtime.model.robust_queries.latest.clone()
 return head.action_decoder(output)[:,-8:],queries,runtime.model.robust_alignment_head(queries.float())

def metrics(pred,query,target,current):
 pn,tn,cn=F.normalize(pred.float(),dim=-1),F.normalize(target.float(),dim=-1),F.normalize(current.float(),dim=-1);pv=pn.reshape(1,4,2,768);tv=tn.reshape(1,4,2,768);q=F.normalize(query.float(),dim=-1).reshape(1,4,2,-1);qc=query.float()-query.float().mean(1,keepdim=True)
 return {'absolute_future_cosine':float((pn*tn).sum(-1).mean()),'repeat_current_future_cosine':float((cn*tn).sum(-1).mean()),'future_delta_cosine':float(F.cosine_similarity(pn-cn,tn-cn,dim=-1).mean()),'predicted_delta_MSE':float(((pn-cn)-(tn-cn)).square().mean()),'zero_change_delta_MSE':float((tn-cn).square().mean()),'within_view_time_shuffle_cosine':float((pv*tv.roll(1,dims=1)).sum(-1).mean()),'raw_query_external_wrist_cosine':float((q[:,:,0]*q[:,:,1]).sum(-1).mean()),'centered_raw_query_external_wrist_cosine':float(F.cosine_similarity(qc.reshape(1,4,2,-1)[:,:,0],qc.reshape(1,4,2,-1)[:,:,1],dim=-1).mean()),'head_external_wrist_cosine':float((pv[:,:,0]*pv[:,:,1]).sum(-1).mean()),'target_external_wrist_cosine':float((tv[:,:,0]*tv[:,:,1]).sum(-1).mean()),'per_time_view_cosine':(pn*tn).sum(-1).reshape(4,2).cpu().tolist()}

def probes(samples):
 # Same264-dimensional design and lambda1 for every source; no validation tuning.
 fields=['q_sampler_t050','q_gt_t050','q_sampler_t025','head_sampler_t050'];out=[];projection={}
 def project(x):
  x=np.asarray(x,np.float64);d=x.shape[-1]
  if d not in projection:projection[d]=np.random.default_rng(173+d).standard_normal((d,128))/np.sqrt(d)
  return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-8)@projection[d]
 for field in ['current_only',*fields,'current_plus_q_sampler_t050']:
  xx={};yy={};cc={}
  for split in ['train','validation']:
   own=[r for r in samples if r['split']==split];features=[];target=[];current=[]
   for r in own:
    cur=project(r['current']);q=project(r['q_sampler_t050'] if field=='current_plus_q_sampler_t050' else r[field]) if field!='current_only' else np.zeros((8,128))
    first=cur if field in ['current_only','current_plus_q_sampler_t050'] else np.zeros_like(cur);features.append(np.concatenate([first,q,np.eye(8)],axis=-1))
    target.append(F.normalize(r['target'].float(),dim=-1).numpy());current.append(F.normalize(r['current'].float(),dim=-1).numpy())
   xx[split]=np.concatenate(features);yy[split]=np.concatenate(target);cc[split]=np.concatenate(current)
  mean=xx['train'].mean(0);scale=np.maximum(xx['train'].std(0),.01);x=(xx['train']-mean)/scale;xv=(xx['validation']-mean)/scale;ymean=yy['train'].mean(0);weights=np.linalg.solve(x.T@x+np.eye(x.shape[1]),x.T@(yy['train']-ymean));pred=xv@weights+ymean;target=yy['validation'];cur=cc['validation'];pred/=np.maximum(np.linalg.norm(pred,axis=-1,keepdims=True),1e-8)
  out.append({'source':field,'train_episodes':20,'validation_episodes':10,'train_windows':40,'validation_windows':20,'fixed_input_dimensions':264,'ridge_lambda':1,'future_cosine':float(np.mean(np.sum(pred*target,axis=-1))),'repeat_current_future_cosine':float(np.mean(np.sum(cur*target,axis=-1))),'delta_MSE':float(np.mean(((pred-cur)-(target-cur))**2)),'zero_change_delta_MSE':float(np.mean((target-cur)**2)),'diagnostic_probe_not_deployed_policy':True,'negative_probe_not_proof_of_absent_information':True})
 return out

def main():
 out=BASE/'outputs/diagnostics/robustwam_cosmos'/os.environ['SLURM_JOB_ID'];out.mkdir(parents=True,exist_ok=True);status={'status':'running','job_id':os.environ['SLURM_JOB_ID'],'samples':0};write(out/'status.json',status);started=time.perf_counter()
 try:
  runtime,checkpoint=load_runtime('robustwam_cosmos',out);teacher=DiagnosticTeacher('cls');rows=[];saved=[]
  with torch.no_grad():
   for split in ['train','validation']:
    data,specs=data_items(split)
    for i,spec in enumerate(specs):
     item=data.at(spec);seed=9500+i+(0 if split=='train' else 100);f,_=runtime.action_conditioning_pass(item['current'],seed);memory=f[17].to(runtime.model.action_model.dtype);state=torch.from_numpy(item['state'])[None].cuda().to(memory.dtype);gt=torch.from_numpy(item['actions'])[None].cuda().to(memory.dtype)
     generator=torch.Generator(device='cuda').manual_seed(seed+1);noise=torch.randn(gt.shape,device='cuda',dtype=memory.dtype,generator=generator);trajectory=noise.clone();captured={}
     for t in [1,.75,.5,.25]:
      velocity,qs,ps=step(runtime,memory,state,trajectory,t);_,qg,pg=step(runtime,memory,state,(1-t)*gt+t*noise,t);captured[t]=(qs.clone(),ps.clone(),qg.clone(),pg.clone());trajectory=trajectory-.25*velocity
      if t==1:assert torch.equal(qs,qg) and torch.equal(ps,pg),'Matched noise-only t1 must agree'
     sampled=action(runtime,memory,item['current'],seed);assert np.array_equal(trajectory[0,:,:7].float().cpu().numpy(),sampled['raw_normalized']),'Manual trace differs from native four-step sampler'
     # All teacher future frames enter analysis after the complete sampler above.
     target=teacher.targets(item,data,[2,4,6,8]);current=teacher.targets(item,data,[0]).repeat(1,4,1)
     for t,(qs,ps,qg,pg) in captured.items():rows.append({'sample':item['key'],'split':split,'action_noise_time':t,'model_mode':'eval for both conditions; input distribution separated from noise time','sampler':metrics(ps,qs,target,current),'noisy_GT_action':metrics(pg,qg,target,current),'raw_query_GT_sampler_relative_L2':float((qs-qg).norm()/qg.norm().clamp_min(1e-8)),'raw_query_GT_sampler_max_abs':float((qs-qg).abs().max()),'teacher_only_after_sampling':True})
     lo=np.asarray(runtime.adapter.stats['min']);hi=np.asarray(runtime.adapter.stats['max']);mask=runtime.adapter.stats.get('mask',np.ones(7,dtype=bool));a=item['actions'][:,:7];phys=np.where(mask,.5*(a+1)*(hi-lo)+lo,a);executed=phys.copy();executed[:,6]=np.where(phys[:,6]<.5,1,-1)
     qs,ps,qg,pg=captured[.5];saved.append({'sample':item['key'],'split':split,'episode_index':item['episode_index'],'q_sampler_t050':qs[0].float().cpu(),'q_gt_t050':qg[0].float().cpu(),'q_sampler_t025':captured[.25][0][0].float().cpu(),'head_sampler_t050':ps[0].float().cpu(),'current':current[0].cpu(),'target':target[0].cpu(),'sampled_vs_demo_actions':differences(sampled,{'executed':executed,'raw_normalized':a}),'different_actions_not_automatically_wrong_future':True});status['samples']=len(saved);write(out/'status.json',status)
  torch.save(saved,out/'bounded_query_probe_samples.pt');probe_rows=probes(saved);result={'status':'completed','checkpoint':checkpoint,'job_id':os.environ['SLURM_JOB_ID'],'matched_times':rows,'probes':probe_rows,'sampled_action_differences':[{'sample':r['sample'],'split':r['split'],**r['sampled_vs_demo_actions']} for r in saved],'query_cache_bytes':(out/'bounded_query_probe_samples.pt').stat().st_size,'same_time_t1_agreement_all_samples':True,'dropout_probabilities':sorted({m.p for m in runtime.model.action_model.modules() if isinstance(m,torch.nn.Dropout)}),'single_trained_model_seed':0,'new_policy_training':False,'seconds':time.perf_counter()-started};write(out/'result.json',result);verify_v3();status.update(status='completed');print('Robust same-time/query/head diagnostic complete',len(saved),flush=True)
 except Exception:status.update(status='failed',error=traceback.format_exc());raise
 finally:write(out/'status.json',status)
if __name__=='__main__':main()
