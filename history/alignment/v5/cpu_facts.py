"""Bounded checkpoint/teacher-tensor arithmetic on CPU; no model forward."""
from .common import *
import torch,statistics,gc
from torch.nn import functional as F
def main():
 torch.set_num_threads(4);verify();rows=[]
 for case in range(300,330):
  path=ROOT/f'alignment/v3/outputs/svam_targets/case{case:04d}/targets.pt';d=torch.load(path,map_location='cpu',weights_only=False);row={'case':case,'episode_index':d['identity']['spec']['episode_index']}
  for branch in ['semantic','geometry']:
   target=d['targets'][branch].float();ref=d['reference'][branch].float().expand_as(target);cos=F.cosine_similarity(ref,target,dim=-1)
   row[branch]={'all_time_MSE':float(F.mse_loss(ref,target)),'future_MSE':float(F.mse_loss(ref[1:],target[1:])),'future_cosine':float(cos[1:].mean()),'current_cosine':float(cos[:1].mean()),'future_external_cosine':float(cos[1:,0].mean()),'future_wrist_cosine':float(cos[1:,1].mean())}
  rows.append(row);del d
 baseline={b:{k:statistics.mean(r[b][k] for r in rows) for k in rows[0][b]} for b in ['semantic','geometry']};write(BASE/'learning/repeat_current_CPU.json',{'scope':'exact existing30 generated validation targets/10 episodes; CPU tensor arithmetic only, no model inference','cases':rows,'mean':baseline})
 decoder=[]
 for seed in range(3):
  path=ROOT/f'alignment/v3/outputs/distillation/seed{seed}/step_08000.pt';d=torch.load(path,map_location='cpu',weights_only=False);states=d['optimizer']['state'];steps=[int(x['step']) for x in states.values() if 'step' in x];decoder.append({'seed':seed,'path':str(path.relative_to(ROOT)),'sha256':sha(path),'saved_step':d['step'],'optimizer_parameter_step_min':min(steps),'optimizer_parameter_step_max':max(steps),'optimizer_param_groups':[{k:g[k] for k in ['lr','betas','weight_decay']} for g in d['optimizer']['param_groups']],'architecture':d['decoupler_architecture']});del d;gc.collect()
 write(BASE/'learning/decoder_checkpoint_metadata.json',decoder)
 plan=json.loads((BASE/'plan.json').read_text());series=[]
 for model in plan['models']:
  root=(ROOT/model['checkpoint']).parent
  for step in [0,500,1000,2500,5000]:
   p=root/f'step_{step:05d}.pt'
   if not p.exists():series.append({'mode':model['mode'],'step':step,'status':'unavailable'});continue
   d=torch.load(p,map_location='cpu',weights_only=False);params=d['parameters'];weights={n:v for n,v in params.items() if n.startswith('svam_fusion.')};assert weights
   action_B=[x.float().norm().square() for n,x in params.items() if n.startswith('action_model.') and n.endswith('lora_B')];series.append({'mode':model['mode'],'step':step,'path':str(p.relative_to(ROOT)),'saved_step':d['step'],'output_weight_Frobenius':float(weights['svam_fusion.output.weight'].float().norm()),'output_bias_L2':float(weights['svam_fusion.output.bias'].float().norm()),'context_weight_Frobenius':float(weights['svam_fusion.context.weight'].float().norm()),'action_LoRA_B_combined_Frobenius':float(torch.stack(action_B).sum().sqrt()),'actual_action_LoRA_modules':len(action_B),'full_original_action_head_frozen':True});del d,weights;gc.collect()
 write(BASE/'learning/fusion_parameter_progress.json',series);verify();print('CPU target references, optimizer counts and fusion/action parameter progress completed')
if __name__=='__main__':main()
