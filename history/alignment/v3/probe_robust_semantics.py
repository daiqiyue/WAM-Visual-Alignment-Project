"""Probe future-query semantics on the deployed action sampler, teachers loss/analysis only."""
from .common import *
import argparse
import torch
from torch.nn import functional as F
from .methods import setup,freeze_identity
from .data import ExpandedWindows

def main():
 p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);args=p.parse_args()
 out=BASE/'outputs/robust_deployed_semantics';out.mkdir(exist_ok=True);torch.set_num_threads(8);torch.use_deterministic_algorithms(True)
 runtime=setup('robustwam_cosmos',out,0,inference=False);payload=torch.load(args.checkpoint,map_location='cpu',weights_only=False);assert payload['identity']==freeze_identity(runtime)
 own=dict(runtime.model.named_parameters());assert set(payload['parameters'])=={n for n,p0 in own.items() if p0.requires_grad}
 with torch.no_grad():
  for n,v in payload['parameters'].items():own[n].copy_(v.to(own[n].device))
 runtime.model.eval().requires_grad_(False);data=ExpandedWindows('validation');rows=[]
 with torch.no_grad():
  for i in range(142):
   item=data.get(i)
   # Run ordinary execution first. GT future teacher is computed only afterward.
   action=runtime.predict_action(item['current'],900+i);pred=runtime.model.robust_alignment_head(runtime.model.robust_queries.latest.float()).clone()
   target=runtime.teacher.targets(item,data);current=runtime.teacher.targets(item,data,offsets=[0]).repeat(1,4,1)
   mask=torch.from_numpy(item['future_valid'].repeat(2)).cuda().float()[None]
   def average(value):return float((value*mask).sum()/mask.sum().clamp_min(1))
   pn,tn,cn=F.normalize(pred,dim=-1),F.normalize(target,dim=-1),F.normalize(current,dim=-1)
   row={'sample':item['key'],'query_future_cosine':average((pn*tn).sum(-1)),'repeat_current_future_cosine':average((cn*tn).sum(-1)),'query_unit_feature_MSE':average((pn-tn).square().mean(-1)),'repeat_current_unit_feature_MSE':average((cn-tn).square().mean(-1)),'query_vs_current_cosine':average((pn*cn).sum(-1)),'query_temporal_delta_cosine':average(F.cosine_similarity(pn-cn,tn-cn,dim=-1)),'predicted_temporal_delta_mean_square':average((pn-cn).square().mean(-1)),'true_temporal_delta_mean_square':average((tn-cn).square().mean(-1)),'future_valid_tokens':int(mask.sum()),'teachers_computed_after_ordinary_action_sampling':True,'physical_actions_finite':bool(torch.from_numpy(action).isfinite().all())}
   pv,tv=pn.reshape(1,4,2,768),tn.reshape(1,4,2,768)
   row['predicted_external_wrist_cosine']=float((pv[:,:,0]*pv[:,:,1]).sum(-1).mean());row['teacher_external_wrist_cosine']=float((tv[:,:,0]*tv[:,:,1]).sum(-1).mean())
   shifted=tv.roll(1,dims=1).reshape_as(tn);row['query_shuffled_time_target_cosine']=average((pn*shifted).sum(-1));rows.append(row)
 keys=[k for k in rows[0] if k not in ['sample','teachers_computed_after_ordinary_action_sampling','physical_actions_finite','future_valid_tokens']]
 aggregate={k:sum(r[k] for r in rows)/len(rows) for k in keys}
 write(out/'result.json',{'checkpoint_step':payload['step'],'checkpoint_sha256':hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),'job_id':os.environ.get('SLURM_JOB_ID'),'windows':142,'episodes':71,'scope':'prediction head retained solely for this diagnostic; actual rollout evaluator deletes teacher/head','aggregate':aggregate,'samples':rows,'not_control_robustness':True});print(json.dumps(aggregate,indent=2))
if __name__=='__main__':main()
