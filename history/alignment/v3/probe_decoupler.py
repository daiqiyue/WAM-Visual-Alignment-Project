"""Held-out interventions on the locked self-generated representation predictor."""
from .common import *
import argparse
import torch
from torch.nn import functional as F
from .svam_factory import Decouplers,ARCHITECTURE

def main():
 p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);args=p.parse_args()
 torch.set_num_threads(8);checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
 assert checkpoint['decoupler_architecture']==ARCHITECTURE
 dec=Decouplers().cuda().eval().requires_grad_(False);dec.load_state_dict(checkpoint['decouplers'],strict=True)
 rows=[]
 with torch.no_grad():
  for i in range(300,330):
   path=BASE/f'outputs/svam_targets/case{i:04d}'
   generated=torch.load(path/'generated.pt',map_location='cpu',weights_only=False);teachers=torch.load(path/'targets.pt',map_location='cpu',weights_only=False)
   feat=generated['first_feature'].cuda();refs={k:v[None].cuda().float() for k,v in teachers['reference'].items()};targets={k:v[None].cuda().float() for k,v in teachers['targets'].items()}
   other=BASE/f'outputs/svam_targets/case{300+(i-299)%30:04d}/generated.pt';shuffled=torch.load(other,map_location='cpu',weights_only=False)['first_feature'].cuda()
   for intervention in ['intact','zero_future_video','zero_current_video','zero_all_video','shuffle_video_case','zero_current_reference']:
    x=feat.clone();reference=refs
    if intervention=='zero_future_video':x[:,392:]=0
    if intervention=='zero_current_video':x[:,:392]=0
    if intervention=='zero_all_video':x.zero_()
    if intervention=='shuffle_video_case':x=shuffled
    if intervention=='zero_current_reference':reference={k:torch.zeros_like(v) for k,v in refs.items()}
    predicted=dec(x,reference);row={'case':i,'intervention':intervention}
    for k in targets:row[k+'_future_MSE']=float(F.mse_loss(predicted[k][:,1:],targets[k][:,1:]))
    rows.append(row)
 aggregate={name:{k:sum(r[k] for r in rows if r['intervention']==name)/30 for k in ['semantic_future_MSE','geometry_future_MSE']} for name in sorted({r['intervention'] for r in rows})}
 write(BASE/'evidence/decoupler_heldout_interventions.json',{'checkpoint_sha256':hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),'checkpoint_step':checkpoint['step'],'cases':30,'episodes':10,'target_source':'C0_generated_video_only','aggregate':aggregate,'samples':rows,'interpretation':'Input interventions diagnose dependence; neither MSE nor dependence establishes control robustness.'})
 print(json.dumps(aggregate,indent=2))
if __name__=='__main__':main()
