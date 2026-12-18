"""Same normalized decoder/corpus/objective as seed0, independent matched seed1/2 initialization."""
from .common import *
import argparse,traceback,time
import numpy as np
import torch
from torch.nn import functional as F
from .svam_factory import Decouplers
from .checkpoint import rng,restore_rng


def main():
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True,choices=[1,2]);p.add_argument('--updates',type=int,default=2000);p.add_argument('--resume');args=p.parse_args()
 assert (ROOT/'formal_config_v3.json').exists(),'Formal configuration must be locked'
 out=BASE/'outputs/distillation'/f'seed{args.seed}';out.mkdir(parents=True,exist_ok=True)
 status={'status':'running','job_id':os.environ.get('SLURM_JOB_ID'),'updates':0};write(out/'status.json',status)
 try:
  torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False;torch.manual_seed(100+args.seed);torch.cuda.manual_seed_all(100+args.seed)
  plan=json.loads((BASE/'svam_corpus_plan.json').read_text());c0=json.loads((ROOT/'alignment/configs/C0.json').read_text())['identity_sha256']
  assert json.loads((BASE/'outputs/decoupler_fit/status.json').read_text())['status']=='completed','Small decoupler fit gate not passed'
  assert len(plan['train'])==300 and len(plan['validation'])==30
  assert {r['episode_index'] for r in plan['train']}.isdisjoint(r['episode_index'] for r in plan['validation'])
  corpus={}
  for i in range(330):
   path=BASE/f'outputs/svam_targets/case{i:04d}';generated=torch.load(path/'generated.pt',map_location='cpu',weights_only=False);targets=torch.load(path/'targets.pt',map_location='cpu',weights_only=False)
   assert targets['target_source']=='C0_generated_video_only' and generated['C0']==c0
   feature=generated['first_feature'];assert hashlib.sha256(feature.float().numpy().tobytes()).hexdigest()==generated['first_feature_sha256']
   expected=plan['train'][i] if i<300 else plan['validation'][i-300];assert generated['spec']==expected
   corpus[i]={'feature':feature,'reference':targets['reference'],'targets':targets['targets']}
  dec=Decouplers().cuda();optimizer=torch.optim.AdamW(dec.parameters(),lr=1e-4,weight_decay=1e-8)
  def batch(i):
   row=corpus[i]
   return row['feature'].cuda(),{k:v[None].cuda().float() for k,v in row['reference'].items()},{k:v[None].cuda().float() for k,v in row['targets'].items()}
  @torch.no_grad()
  def evaluate(step):
   dec.eval();rows=[]
   for i in list(range(0,300,10))+list(range(300,330)):
    feat,ref,target=batch(i);pred=dec(feat,ref);row={'case':i,'split':'train' if i<300 else 'validation','raw_video_feature_RMS':float(feat.float().square().mean().sqrt())}
    for k in target:
     row[k+'_mse']=float(F.mse_loss(pred[k],target[k]));row[k+'_future_mse']=float(F.mse_loss(pred[k][:,1:],target[k][:,1:]));row[k+'_future_cosine']=float(F.cosine_similarity(pred[k][:,1:],target[k][:,1:],dim=-1).mean())
     row[k+'_repeat_current_mse']=float(F.mse_loss(ref[k].expand_as(target[k])[:,1:],target[k][:,1:]))
     row[k+'_reference_RMS']=float(ref[k].square().mean().sqrt());row[k+'_prediction_RMS']=float(pred[k].square().mean().sqrt())
    rows.append(row)
   metric={k:float(np.mean([r[k] for r in rows if r['split']=='validation'])) for k in rows[0] if k not in ['case','split']}
   value={'step':step,'validation':metric,'samples':rows,'not_closed_loop_success':True};write(out/f'validation_{step:05d}.json',value)
   with (out/'curves.jsonl').open('a') as f:f.write(json.dumps({'step':step,**metric})+'\n')
   return sum(metric[k+'_future_mse'] for k in ['semantic','geometry'])
  start_step=0
  if args.resume:
   saved=torch.load(args.resume,map_location='cpu',weights_only=False)
   assert saved['C0']==c0 and saved['plan_hash']==plan['identity_sha256'] and saved['decoupler_architecture']==getattr(dec,'architecture','raw_v2')
   dec.load_state_dict(saved['decouplers'],strict=True);optimizer.load_state_dict(saved['optimizer']);restore_rng(saved['rng']);start_step=saved['step']
   best=saved['validation_future_mse_sum']
   initial_metrics=json.loads((out/'validation_00000.json').read_text())['validation'];initial=sum(initial_metrics[k+'_future_mse'] for k in ['semantic','geometry'])
  else:best=evaluate(0);initial=best
  def checkpoint(step,path):
   temp=path.with_suffix('.partial');torch.save({'C0':c0,'v3_interface':'native_float32_pixels_timestep_v1','formal_distillation_seed':args.seed,'decouplers':dec.state_dict(),'optimizer':optimizer.state_dict(),'step':step,'rng':rng(),'plan_hash':plan['identity_sha256'],'validation_future_mse_sum':best,'decoupler_architecture':getattr(dec,'architecture','raw_v2')},temp);temp.replace(path)
  if start_step==0:checkpoint(0,out/'best.pt')
  for step in range(start_step,args.updates):
   index=step%300;feat,ref,target=batch(index);dec.train();optimizer.zero_grad(set_to_none=True)
   pred=dec(feat,ref);losses={k:F.mse_loss(pred[k],target[k]) for k in target};sum(losses.values()).backward();torch.nn.utils.clip_grad_norm_(dec.parameters(),1);optimizer.step()
   if (step+1)%25==0:
    row={'step':step+1,'case':index,**{k+'_mse':float(v.detach()) for k,v in losses.items()}}
    with (out/'updates.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    print(json.dumps(row),flush=True)
   if (step+1)==250 or (step+1)%500==0 or (step+1)==args.updates:
    score=evaluate(step+1)
    if score<best:best=score;checkpoint(step+1,out/'best.pt')
    checkpoint(step+1,out/f'step_{step+1:05d}.pt');status.update({'updates':step+1,'best_validation_future_mse_sum':best});write(out/'status.json',status)
  assert best<initial,'Held-out decoder did not improve; do not launch formal S-VAM action training'
  import shutil
  selected=out/'selected.pt'
  if selected.exists():assert selected.read_bytes()==(out/'best.pt').read_bytes()
  else:shutil.copyfile(out/'best.pt',selected)
  chosen=torch.load(selected,map_location='cpu',weights_only=False)
  write(out/'selection_lock.json',{'selected_step':chosen['step'],'sha256':hashlib.sha256(selected.read_bytes()).hexdigest(),'formal_distillation_seed':args.seed,'initialization_seed':100+args.seed,'selection':'lowest all30 held-out semantic+geometry future MSE through8000, no closed-loop/final outcomes','C0':c0,'plan_hash':plan['identity_sha256'],'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
  status.update({'status':'completed','initial_validation_future_mse_sum':initial,'best_validation_future_mse_sum':best,'heldout_improved':best<initial,'train_targets':300,'validation_targets':30})
 except Exception:status.update({'status':'failed','error':traceback.format_exc()});raise
 finally:write(out/'status.json',status)
if __name__=='__main__':main()
