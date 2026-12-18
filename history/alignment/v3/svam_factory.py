"""One-factor S-VAM correction: normalize high-scale Cosmos tokens before decoupling.

The common action/video trainer is unchanged. Both S-VAM and its structure control
use this factory; no parameters are added and the raw action-memory residual stays
native. A distinct checkpoint mode prevents silently using the raw decoder factory.
"""
from .common import *
import torch
from torch.nn import functional as F
from src.svam import Decouplers as RawDecouplers
from .methods import setup as common_setup

ARCHITECTURE='per_token_input_layernorm_no_affine_v1'
class Decouplers(RawDecouplers):
 architecture=ARCHITECTURE
 def forward(self,features,references):
  return super().forward(F.layer_norm(features.float(),(features.shape[-1],)),references)

def setup(mode,out,seed=0,decoupler=None,inference=False):
 assert mode in ['svam_cosmos','svam_structure_control']
 runtime=common_setup(mode,out,seed,None,inference)
 with torch.random.fork_rng(devices=[torch.cuda.current_device()]):normalized=Decouplers().cuda()
 normalized.load_state_dict(runtime.model.svam_decouplers.state_dict(),strict=True)
 if decoupler:
  payload=torch.load(decoupler,map_location='cpu',weights_only=False)
  assert payload['C0']==runtime.c0['identity_sha256'] and payload['decoupler_architecture']==ARCHITECTURE
  assert payload['plan_hash']==json.loads((BASE/'svam_corpus_plan.json').read_text())['identity_sha256']
  normalized.load_state_dict(payload['decouplers'],strict=True)
 normalized.eval().requires_grad_(False);runtime.model.svam_decouplers=normalized
 runtime.mode=mode+'_inputnorm_v3'
 extra=Path(out)/'source_snapshot_svam';extra.mkdir(exist_ok=True)
 for name in ['svam_factory.py','svam_entry.py']:
  source=BASE/name;target=extra/name
  if target.exists():assert target.read_bytes()==source.read_bytes(),'S-VAM factory source changed across resume'
  else:target.write_bytes(source.read_bytes())
 write(Path(out)/'svam_architecture.json',{'architecture':ARCHITECTURE,'checkpoint_mode':runtime.mode,'same_for_distillation_and_structure_control':True,'adds_trainable_parameters':0,'raw_action_memory_residual_unchanged':True,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
 return runtime
