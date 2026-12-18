"""Current-observation-only inference adapters for pinned robot checkpoints.

No API in this module accepts a reference or a training sample dictionary.
"""
from contextlib import contextmanager
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class CurrentObservation:
    image: np.ndarray
    wrist_image: np.ndarray
    proprio: np.ndarray
    instruction: str


def assert_compute_node():
    import socket
    if not os.environ.get("SLURM_JOB_ID") or "login" in socket.gethostname():
        raise RuntimeError("Model execution requires an allocated Slurm compute node")
    if not torch.cuda.is_available():
        raise RuntimeError("Slurm job has no usable CUDA GPU")


@contextmanager
def audit_loads(destination):
    """Expose every non-strict upstream load; robot overlays are validated separately."""
    events = []
    original = torch.nn.Module.load_state_dict

    def load(module, state_dict, strict=True, **kwargs):
        own = module.state_dict()
        event = {"module": type(module).__name__, "strict": strict, "checkpoint_keys": len(state_dict), "model_keys": len(own), "missing_keys": sorted(set(own)-set(state_dict)), "unexpected_keys": sorted(set(state_dict)-set(own)), "shape_mismatches": [k for k in set(own)&set(state_dict) if own[k].shape != state_dict[k].shape]}
        events.append(event)
        return original(module, state_dict, strict=strict, **kwargs)
    torch.nn.Module.load_state_dict = load
    try:
        yield events
    finally:
        torch.nn.Module.load_state_dict = original
        Path(destination).write_text(json.dumps(events, indent=2)+"\n")


class DiT4DiT:
    name = "dit4dit"
    frame_indices = list(range(0,9,2))
    fps = 10.0
    steps = 20
    cfg = 1.0
    action_conditioned = False
    replan_steps = 8

    def __init__(self, out):
        assert_compute_node()
        sys.path.insert(0,str(ROOT / "vendor/DiT4DiT"))
        from DiT4DiT.model.framework.DiT4DiT import DiT4DiT as Native
        source = Path(os.environ.get("DIT4DIT_ROBOT_DIR",str(ROOT / "assets/mondo-robotics/dit4dit-model/dit4dit_libero")))
        if os.environ.get("DIT4DIT_ROBOT_DIR"):
            proof=json.loads((source/"verified_C0.json").read_text())
            c0=json.loads((ROOT.parent/"alignment/configs/C0.json").read_text())
            assert proof['C0']==c0['identity_sha256'],'Staged checkpoint identity changed'
        self.config = OmegaConf.load(source / "config.yaml")
        self.config.framework.cosmos25.base_model = str(ROOT / "assets/nvidia/Cosmos-Predict2.5-2B")
        self.config.framework.cosmos25.revision = "0d37c7498f54cee3c599d438d895a0a4a8608064"
        with audit_loads(out / "load_audit.json"):
            print("DiT4DiT: restoring pinned Cosmos components", flush=True)
            self.model = Native(self.config)
            print("DiT4DiT: assigning complete robot checkpoint strictly", flush=True)
            weights = torch.load(source / "final_model/pytorch_model.pt", map_location="cpu", weights_only=True, mmap=True)
            # The release is a complete state dict. Assignment avoids reading then
            # overwriting every frozen base mmap page on Lustre; key checks stay strict.
            self.model.load_state_dict(weights, strict=True, assign=True)
            del weights
        self.model.eval().requires_grad_(False).to("cuda")
        print("DiT4DiT: GPU transfer complete", flush=True)
        self.stats = next(iter(json.loads((source/"dataset_statistics.json").read_text()).values()))["action"]
        OmegaConf.save(self.config, out / "effective_config.yaml")

    def image(self,current):
        import cv2
        return np.concatenate([cv2.resize(im,(224,224),interpolation=cv2.INTER_AREA) for im in (current.image,current.wrist_image)],axis=1)

    @torch.inference_mode()
    def reconstruct(self,current):
        e = self.model.backbone_interface.extractor
        x = torch.from_numpy(self.image(current).copy()).permute(2,0,1)[None,:,None].cuda().to(e.vae.dtype)/127.5-1
        z = e._encode_video_to_latents_norm(x)
        out = e._decode_latents_to_video(z)
        return (out[0].permute(0,2,3,1).float().clamp(0,1)*255).byte().cpu().numpy()

    @torch.inference_mode()
    def generate(self,current,seed):
        e = self.model.backbone_interface.extractor
        image = self.image(current)
        x = torch.from_numpy(image.copy()).permute(2,0,1)[None,None].float()/255
        generator = torch.Generator(device=e.device).manual_seed(seed)
        # Independent path: full multistep denoising and VAE decode, no future input.
        _, video, _ = e(prompts=[current.instruction], videos=x, height=224,width=448, num_inference_steps=self.steps, generator=generator, num_frames_out=5, gt_future_videos=None,return_pred_future_video=True, conditional_frame_timestep=float(self.config.framework.cosmos25.conditional_frame_timestep))
        return (video[0].permute(0,2,3,1).float().clamp(0,1)*255).byte().cpu().numpy()

    @torch.inference_mode()
    def action(self,current,seed):
        # Keep native future_num_inference_steps=1 / high-noise feature path.
        state=np.stack([np.sin(current.proprio),np.cos(current.proprio)],axis=-1).reshape(1,-1)
        norm = self.model.predict_action([{"image":[self.image(current)],"lang":current.instruction,"state":state}])["normalized_actions"][0,:,:7]
        norm=np.clip(norm,-1,1)
        norm[:,6]=np.where(norm[:,6]<0.5,0,1)
        lo,hi=np.array(self.stats["min"]),np.array(self.stats["max"])
        return np.where(self.stats.get("mask",np.ones(7,dtype=bool)),0.5*(norm+1)*(hi-lo)+lo,norm)
