from .common import *
import torch,numpy as np,argparse
from torch.nn import functional as F
from src.svam import Decouplers
from .checkpoint import rng,restore_rng

def main():
 assert os.environ.get('SLURM_JOB_ID')
 parser=argparse.ArgumentParser();parser.add_argument('--updates',type=int,default=256);parser.add_argument('--capacity-diagnostic',action='store_true');args=parser.parse_args()
 out=BASE/'outputs/decoupler_fit';out.mkdir(parents=True,exist_ok=True);status={'status':'running','job_id':os.environ['SLURM_JOB_ID']};write(out/'status.json',status)
 try:
  torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False;torch.manual_seed(100);torch.cuda.manual_seed_all(100)
  cases=[0,6,15,24];corpus=[]
  for i in cases:
   p=BASE/f'outputs/svam_targets/case{i:04d}';g=torch.load(p/'generated.pt',map_location='cpu',weights_only=False);t=torch.load(p/'targets.pt',map_location='cpu',weights_only=False)
   assert t['target_source']=='C0_generated_video_only' and g['generated_video_all_finite'] and g['sampling_precision']=='full_native_cuda_autocast_bfloat16'
   assert hashlib.sha256(g['first_feature'].float().numpy().tobytes()).hexdigest()==g['first_feature_sha256']
   corpus.append((g['first_feature'].cuda(),{k:v[None].cuda().float() for k,v in t['reference'].items()},{k:v[None].cuda().float() for k,v in t['targets'].items()}))
  dec=Decouplers().cuda();opt=torch.optim.AdamW(dec.parameters(),lr=1e-4,weight_decay=1e-8)
  @torch.no_grad()
  def evaluate():
   dec.eval();rows=[]
   for f,r,t in corpus:
    p=dec(f,r);rows.append({k:float(F.mse_loss(p[k][:,1:],t[k][:,1:])) for k in p})
   return {k:float(np.mean([r[k] for r in rows])) for k in rows[0]}
  initial=evaluate();capacity={}
  if args.capacity_diagnostic:
   for name in ['semantic','geometry']:
    x=torch.cat([target[name][:,1:].reshape(-1,target[name].shape[-1]) for _,_,target in corpus]);x=x-x.mean(0,keepdim=True)
    covariance=x.T@x/x.shape[0];eigenvalues=torch.linalg.eigvalsh(covariance).clamp_min(0)
    capacity[name]={'rank256_best_possible_MSE':float((eigenvalues.sum()-eigenvalues[-256:].sum())/x.shape[-1]),'centered_target_variance_per_channel':float(eigenvalues.mean())}
    del x,covariance,eigenvalues
  def update(index):
   dec.train();f,r,t=corpus[index%4];opt.zero_grad(set_to_none=True);p=dec(f,r)
   losses={k:F.mse_loss(p[k],t[k]) for k in p};loss=sum(losses.values());loss.backward();assert torch.isfinite(loss)
   norms={k:float(torch.nn.utils.clip_grad_norm_(getattr(dec,k).parameters(),1)) for k in losses};opt.step()
   return {k:float(v.detach()) for k,v in losses.items()}
  for step in range(args.updates):
   loss=update(step)
   if (step+1)%32==0:print(json.dumps({'step':step+1,**loss}),flush=True)
  final=evaluate();state={'model':{k:v.detach().cpu().clone() for k,v in dec.state_dict().items()},'optimizer':opt.state_dict(),'rng':rng()};torch.save(state,out/'fit_checkpoint.pt')
  expected=update(0);weights={n:p.detach().clone() for n,p in dec.named_parameters()}
  saved=torch.load(out/'fit_checkpoint.pt',map_location='cpu',weights_only=False);dec.load_state_dict(saved['model'],strict=True);opt.load_state_dict(saved['optimizer']);restore_rng(saved['rng']);actual=update(0)
  error=max(float((p-weights[n]).abs().max()) for n,p in dec.named_parameters());assert error==0 and expected==actual
  report={'decoupler_architecture':getattr(dec,'architecture','raw_v2'),'initial_future_mse':initial,'final_future_mse':final,'four_cases':cases,'updates':args.updates,'capacity_bounds':capacity,'target_source':'generated only','raw_video_feature_RMS':[float(f.float().square().mean().sqrt()) for f,_,_ in corpus],'reference_RMS':[{k:float(v.square().mean().sqrt()) for k,v in r.items()} for _,r,_ in corpus],'restore_parameter_error':error,'restore_losses_exact':True,'learned_50percent_or_more':all(final[k]<.5*initial[k] for k in initial)}
  write(out/'tests.json',report);assert report['learned_50percent_or_more'],'Small decoupler fit did not learn; diagnose before300-case training'
  status.update(status='completed',passed=True)
 except Exception:
  import traceback
  status.update(status='failed',error=traceback.format_exc());raise
 finally:write(out/'status.json',status)
if __name__=='__main__':main()
