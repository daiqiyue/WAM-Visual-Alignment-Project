"""Bounded query/head LR diagnostic, frozen C0 features and identical four-sample objectives.

This is not a deployed method or a replacement for the trainable-video experiment.
Both arms freeze exactly the same base parameters; only the new-module LR changes.
"""
from .common import *
import torch,numpy as np
from torch.nn import functional as F
from .methods import setup,supervised
from .data import ExpandedWindows

def main():
 torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.manual_seed(0);torch.cuda.manual_seed_all(0)
 out=BASE/'outputs/query_LR_calibration';out.mkdir(exist_ok=True);status={'status':'running','job_id':os.environ.get('SLURM_JOB_ID')};write(out/'status.json',status)
 try:
  runtime=setup('robustwam_cosmos',out,0);runtime.model.requires_grad_(False);q=runtime.model.robust_queries;head=runtime.model.robust_alignment_head;q.requires_grad_(True);head.requires_grad_(True)
  runtime.e.transformer.eval();runtime.model.action_model.train();initial_q={n:v.detach().clone() for n,v in q.state_dict().items()};initial_head={n:v.detach().clone() for n,v in head.state_dict().items()}
  train=ExpandedWindows('train');validation=ExpandedWindows('validation');cached=[]
  with torch.no_grad():
   for split,indices,data in [('train',range(4),train),('validation',range(0,140,7),validation)]:
    for index in indices:
     item=data.get(index);assert item['future_valid'].all();features,_=runtime.action_conditioning_pass(item['current'],100000+index if split=='train' else 900+index);target=runtime.teacher.targets(item,data);current=runtime.teacher.targets(item,data,offsets=[0]).repeat(1,4,1)
     cached.append({'item':item,'features':features[17].detach(),'target':target,'current_teacher':current,'index':index,'split':split})
  def losses(row):
   i=row['index'];torch.manual_seed(500000+i);torch.cuda.manual_seed_all(500000+i)
   action=runtime.action_loss(row['features'],row['item']);prediction=head(q.latest.float());target=row['target'].expand_as(prediction);alignment=(1-F.cosine_similarity(prediction,target,dim=-1)).mean();return action,alignment,prediction
  @torch.no_grad()
  def evaluate(lr,step,deployed=False):
   records=[]
   for row in cached:
    action,alignment,pred=losses(row)
    if deployed:
     runtime.predict_action(row['item']['current'],900+row['index']);pred=head(q.latest.float())
    target=row['target'].expand_as(pred);current=row['current_teacher'].expand_as(pred);pv=F.normalize(pred,dim=-1).reshape(-1,4,2,768);tv=F.normalize(target,dim=-1).reshape(-1,4,2,768)
    records.append({'split':row['split'],'sample':row['item']['key'],'action_loss':float(action),'query_future_cosine':float(F.cosine_similarity(pred,target,dim=-1).mean()),'repeat_current_future_cosine':float(F.cosine_similarity(current,target,dim=-1).mean()),'predicted_external_wrist_cosine':float((pv[:,:,0]*pv[:,:,1]).sum(-1).mean()),'teacher_external_wrist_cosine':float((tv[:,:,0]*tv[:,:,1]).sum(-1).mean())})
   summary={split:{key:float(np.mean([r[key] for r in records if r['split']==split])) for key in records[0] if key not in ['split','sample']} for split in ['train','validation']};write(out/f'lr{lr:g}_step{step:04d}_{"deployed" if deployed else "noisy_action"}.json',{'lr':lr,'step':step,'deployed_action_sampling':deployed,'summary':summary,'samples':records});print(json.dumps({'lr':lr,'step':step,'deployed':deployed,'summary':summary}),flush=True)
   runtime.model.action_model.train();runtime.e.transformer.eval();return summary
  all_summaries={}
  for lr in [1e-5,1e-4]:
   q.load_state_dict(initial_q);head.load_state_dict(initial_head);optimizer=torch.optim.AdamW([*q.parameters(),*head.parameters()],lr=lr,betas=(.9,.95),weight_decay=1e-8);evaluate(lr,0)
   for step in range(1024):
    row=cached[step%4];optimizer.zero_grad(set_to_none=True);action,alignment,pred=losses(row);total=action+.1*alignment;total.backward();torch.nn.utils.clip_grad_norm_([*q.parameters(),*head.parameters()],1);optimizer.step()
    if step+1 in [128,512,1024]:evaluate(lr,step+1)
   all_summaries[str(lr)]=evaluate(lr,1024,deployed=True)
  write(out/'result.json',{'scope':'four training windows and20 fixed old validation windows; two matched frozen-C0 calibration arms; not closed-loop success or a replacement main pilot','only_changed_factor':'LR of learnable queries and prediction head,1e-5 vs1e-4','objective':'same native action FM plus0.1 teacher cosine, base action/video weights frozen identically in both diagnostic arms','hidden_cache':'24 transient frozen-C0 one-layer feature tensors only, no dataset hidden cache','deployed_summaries':all_summaries});status['status']='completed'
 except Exception:
  import traceback
  status.update({'status':'failed','error':traceback.format_exc()});raise
 finally:write(out/'status.json',status)
if __name__=='__main__':main()
