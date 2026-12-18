"""C0 video initialization, newly initialized FULL action head, separate methods."""
from collections import OrderedDict
from pathlib import Path
import copy
import hashlib
import json
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
for path in [ROOT/'alignment', ROOT/'alignment/scripts', ROOT/'phase1', ROOT/'phase1/scripts']:
    sys.path.insert(0,str(path))
from v3.runtime import V3Runtime
from v3.svam_factory import Decouplers
from src.svam import QueryFusion
from src.teachers import SVAMTeachers
from .readout import LAYERS, MultiLayerActionHead, tensor_digest
from .teachers import PatchTeacher

MODES = ('multilayer_baseline', 'agra_dinov2', 'agra_theia',
         'multilayer_frozen', 'svam', 'svam_structure_control', 'singlelayer_baseline')

def write(path,value):
    path = Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.partial');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)

class Runtime(V3Runtime):
    def __init__(self, out, mode, seed=0, inference=False):
        assert mode in MODES
        joint = mode in ['multilayer_baseline','singlelayer_baseline','agra_dinov2','agra_theia']
        super().__init__(out, mode='agra_cosmos' if joint else 'frozen_video_baseline',
                         action_update='lora', seed=seed)
        self.mode = mode
        self.reference_cache = OrderedDict()
        # Construct a completely new head. No original action parameter is copied.
        native_class = type(self.model.action_model)
        native_config = copy.deepcopy(self.adapter.config)
        del self.model.action_model
        torch.cuda.empty_cache()
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(6000+seed);torch.cuda.manual_seed_all(6000+seed)
            self.model.action_model = MultiLayerActionHead(native_class(native_config)).float().cuda()
        self.action_lora_names = []
        self.action_update = 'full_random_initialization'
        self.initial_head_sha256 = tensor_digest(self.model.action_model)
        self.required_layers = tuple(sorted(set(LAYERS) | {17}))
        self.teacher = None
        self.decoder_sha256 = None
        if mode.startswith('agra_'):
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                torch.manual_seed(6100+seed);torch.cuda.manual_seed_all(6100+seed)
                self.model.alignment_projector = nn.Sequential(nn.LayerNorm(2048), nn.Linear(2048,768)).cuda()
            if not inference:
                self.teacher = PatchTeacher('theia' if mode == 'agra_theia' else 'dinov2')
        if mode.startswith('svam'):
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                torch.manual_seed(100+seed);torch.cuda.manual_seed_all(100+seed)
                self.model.svam_decouplers = Decouplers().cuda()
                self.model.svam_fusion = QueryFusion().cuda()
            if mode == 'svam':
                selected = ROOT/f'alignment/v3/outputs/distillation/seed{seed}/selected.pt'
                lock = json.loads(selected.with_name('selection_lock.json').read_text())
                self.decoder_sha256 = hashlib.sha256(selected.read_bytes()).hexdigest()
                assert self.decoder_sha256 == lock['sha256']
                payload = torch.load(selected,map_location='cpu',weights_only=False)
                assert payload['C0'] == self.c0['identity_sha256']
                assert payload['decoupler_architecture'] == 'per_token_input_layernorm_no_affine_v1'
                self.model.svam_decouplers.load_state_dict(payload['decouplers'],strict=True)
            self.model.svam_decouplers.eval().requires_grad_(False)
            self.current_teachers = SVAMTeachers(Path(out)/'current_teachers')
        self.model.eval()
        self.initialization = dict(
            mode=mode, seed=seed, video_C0=self.c0['identity_sha256'],
            released_C0_prior='libero_all', post_training='LIBERO-10 only',
            action_initialization='fresh native constructor; no released action weights retained',
            initial_action_and_bridge_sha256=self.initial_head_sha256,
            action_parameters=sum(p.numel() for p in self.model.action_model.parameters()),
            action_trainable_parameters=sum(p.numel() for p in self.model.action_model.parameters() if p.requires_grad),
            video_trainable=self.video_trainable, video_update='rank8 Q/V LoRA' if joint else 'frozen',
            video_layers_zero_based=list(LAYERS), extraction='post-transformer-block forward hook',
            memory_shape=[1,784,2048], time_groups=[[0],[2,4,6,8]],
            cameras=['external','wrist'], grid=[2,14,28], rgb_alignment_offsets=[0,2],
            decoder_sha256=self.decoder_sha256, original_action_normalization=True,
            bridge='shared LN + 2048->256 + four spatial-token transformer blocks + 256->2048',
            action_architecture='native DiT-B: eight alternating cross/self pairs; all weights trainable',
            reference_to_AGRA='multi-depth routing follows paper; head size/order/shared narrow bridge and clip horizon are adaptations')
        dependency_paths=[
            'alignment/v3/runtime.py','alignment/src/runtime.py','alignment/src/svam.py',
            'alignment/v3/svam_factory.py','alignment/src/teachers.py',
            'phase1/vendor/DiT4DiT/DiT4DiT/model/modules/action_model/ActionDiT.py',
            'phase1/vendor/DiT4DiT/DiT4DiT/model/modules/action_model/flow_matching_head/cross_attention_dit.py']
        self.initialization['dependency_sha256']={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in dependency_paths}
        self.initialization['torch_version']=str(torch.__version__)
        assert self.initialization['action_parameters'] == self.initialization['action_trainable_parameters']
        write(Path(out)/'initialization.json',self.initialization)

    def action_conditioning_pass(self, current, seed, layers=None):
        # Public input is CurrentObservation only; no item/teacher/future is accepted.
        return super().action_conditioning_pass(current,seed,layers or self.required_layers)

    def current_references(self,current):
        rgb = self.adapter.image(current)[None]
        key = hashlib.sha256(rgb.tobytes()).hexdigest()
        if key not in self.reference_cache:
            self.reference_cache[key] = self.current_teachers.extract(rgb)
        self.reference_cache.move_to_end(key)
        while len(self.reference_cache)>64:
            self.reference_cache.popitem(last=False)
        return {k:v[None].cuda().float() for k,v in self.reference_cache[key].items()}

    def memories(self, features, current):
        selected = [features[17] for _ in LAYERS] if self.mode == 'singlelayer_baseline' else [features[k] for k in LAYERS]
        if self.mode.startswith('svam'):
            with torch.no_grad():
                predicted = self.model.svam_decouplers(features[17], self.current_references(current))
            selected = [self.model.svam_fusion(x,predicted) for x in selected]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            return self.model.action_model.bridge(selected)

    def action_loss(self, memories, window):
        actions = torch.from_numpy(window['actions'])[None].cuda().float()
        mask = torch.from_numpy(window['action_mask'])[None].cuda().float()
        state = torch.from_numpy(window['state'])[None].cuda().float()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            return self.model.action_model(memories,actions,mask,state,
                         repeats=int(self.adapter.config.trainer.repeated_diffusion_steps))

    def alignment_loss(self, features, target, future_valid):
        if target is None:
            return features[8].new_zeros((),dtype=torch.float32)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            pred = self.model.alignment_projector(features[8])
        mask = pred.new_tensor([1.,float(future_valid[0])]).repeat_interleave(392)[None]
        return ((1-F.cosine_similarity(pred.float(),target.float(),dim=-1))*mask).sum()/mask.sum()

    @torch.no_grad()
    def predict_action(self,current,seed):
        self.model.eval()
        features,_ = self.action_conditioning_pass(current,seed)
        memories = self.memories(features,current)
        state = np.stack([np.sin(current.proprio),np.cos(current.proprio)],axis=-1).reshape(1,1,-1)
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(seed+1);torch.cuda.manual_seed_all(seed+1)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                normalized = self.model.action_model.predict_action(memories,torch.from_numpy(state).cuda().float())
        normalized = normalized[0,:,:7].float().cpu().numpy()
        normalized=np.clip(normalized,-1,1);normalized[:,6]=np.where(normalized[:,6]<.5,0,1)
        lo,hi=np.array(self.adapter.stats['min']),np.array(self.adapter.stats['max'])
        return np.where(self.adapter.stats.get('mask',np.ones_like(lo,dtype=bool)), .5*(normalized+1)*(hi-lo)+lo, normalized)

    def train_mode(self):
        self.model.eval()
        self.model.action_model.train()
        self.e.transformer.train(self.video_trainable)
        if hasattr(self.model,'svam_fusion'):
            self.model.svam_fusion.train()
        if hasattr(self.model,'alignment_projector'):
            self.model.alignment_projector.train()
