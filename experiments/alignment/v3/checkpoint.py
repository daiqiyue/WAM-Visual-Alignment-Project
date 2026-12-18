from .common import *
import random,numpy as np,torch
from .methods import freeze_identity

def rng():return {'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all()}
def restore_rng(x):
 random.setstate(x['python']);np.random.set_state(x['numpy']);torch.set_rng_state(x['torch']);torch.cuda.set_rng_state_all(x['cuda'])
def save(path,runtime,optimizer,step,coverage=None):
 state={n:p.detach().cpu().clone() for n,p in runtime.model.named_parameters() if p.requires_grad or n.startswith('svam_decouplers.')}
 payload={'identity':freeze_identity(runtime),'parameters':state,'optimizer':optimizer.state_dict(),'rng':rng(),'step':step,'next_sampler_index':step,'coverage':coverage}
 temp=path.with_suffix('.partial');torch.save(payload,temp);temp.replace(path)
 return path.stat().st_size

def load(path,runtime,optimizer):
 saved=torch.load(path,map_location='cpu',weights_only=False);assert saved['identity']==freeze_identity(runtime)
 own={n:p for n,p in runtime.model.named_parameters() if p.requires_grad or n.startswith('svam_decouplers.')}
 assert set(own)==set(saved['parameters'])
 with torch.no_grad():
  for n,p in own.items():assert p.shape==saved['parameters'][n].shape;p.copy_(saved['parameters'][n].to(p.device))
 optimizer.load_state_dict(saved['optimizer']);restore_rng(saved['rng']);assert saved['step']==saved['next_sampler_index']
 return saved
