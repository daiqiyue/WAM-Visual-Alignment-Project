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


class LightWAM:
    name = "lightwam"
    frame_indices = list(range(0, 33, 4))
    fps = 5.0
    steps = 20
    cfg = 1.0
    action_conditioned = False
    replan_steps = 10

    def __init__(self, out):
        assert_compute_node()
        sys.path.insert(0, str(ROOT / "vendor/Light-WAM/src"))
        from lightwam.models.wan22.lightwam import LightWAM as Native
        from hydra.utils import instantiate
        from lightwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
        source = ROOT / "assets/l1ziang/lightwam-checkpoints/lightwam_libero_10"
        self.config = OmegaConf.load(source / "config.yaml")
        cfg = OmegaConf.to_container(self.config.model, resolve=True)
        cfg.pop("_target_")
        cfg["model_id"] = cfg["video_backbone_name"] = "Wan-AI/Wan2.1-T2V-1.3B"
        cfg["load_text_encoder"] = True  # training used cached UMT5 embeddings; restore the same encoder
        video_sched, action_sched, loss = cfg.pop("video_scheduler"), cfg.pop("action_scheduler"), cfg.pop("loss")
        for key, value in video_sched.items():
            cfg["video_" + ("num_train_timesteps" if key == "num_train_timesteps" else key)] = value
        for key, value in action_sched.items():
            cfg["action_" + ("num_train_timesteps" if key == "num_train_timesteps" else key)] = value
        cfg["loss_lambda_action"] = loss.get("lambda_action", 1)
        cfg["loss_lambda_video"] = loss.get("lambda_video", 1)
        cfg["use_first_frame_residual_video_target"] = loss.get("use_first_frame_residual_video_target", False)
        temporal = loss.get("action_temporal_weighting", {})
        for key in ("enabled", "num_prefix_steps", "prefix_weight", "tail_weight"):
            if key in temporal:
                cfg["action_temporal_weighting_" + key] = temporal[key]
        os.environ["DIFFSYNTH_MODEL_BASE_PATH"] = str(ROOT / "assets")
        os.environ["DIFFSYNTH_SKIP_DOWNLOAD"] = "1"
        with audit_loads(out / "load_audit.json") as loads:
            print("Light-WAM: restoring Wan components", flush=True)
            self.model = Native.from_wan22_pretrained(**cfg, device="cuda", torch_dtype=torch.bfloat16)
            # Missing base keys must be adaptation parameters to be supplied by the robot checkpoint.
            for event in loads:
                bad = [k for k in event["missing_keys"] if not any(s in k for s in ("lora_", "wam_adapters"))]
                if bad or event["unexpected_keys"] or event["shape_mismatches"]:
                    raise RuntimeError(f"Unexplained base loading differences: {event['module']}: {bad[:8]}")
            payload = torch.load(source / "checkpoints/weights/step_080000.pt", map_location="cpu", weights_only=True, mmap=True)
            print("Light-WAM: restoring robot modules strictly", flush=True)
            self.model.mot.load_state_dict(payload["mot"], strict=True)
            self.model.state_fusion_action_expert.load_state_dict(payload["state_fusion_action_expert"], strict=True)
            self.model.proprio_encoder.load_state_dict(payload["proprio_encoder"], strict=True)
            del payload
        self.model.eval().requires_grad_(False)
        self.processor = instantiate(self.config.data.train.processor).eval()
        self.processor.set_normalizer_from_stats(load_dataset_stats_from_json(source / "dataset_stats.json"))
        self.contexts = {}
        OmegaConf.save(self.config, out / "release_config.yaml")

    def prepare(self, current):
        import torchvision.transforms.functional as TF
        views = []
        for image in (current.image, current.wrist_image):
            x = torch.from_numpy(np.array(image, copy=True)).permute(2,0,1).float()/255
            views.append(TF.resize(x, [224,224], antialias=True))
        x = (torch.cat(views, dim=-1)*2-1).unsqueeze(0).cuda().to(torch.bfloat16)
        batch = {"state": {"default": torch.tensor(current.proprio, dtype=torch.float32)[None]}}
        batch = self.processor.action_state_transform(batch)
        proprio = self.processor.normalizer.forward(batch)["state"]["default"].cuda().to(torch.bfloat16)
        if current.instruction not in self.contexts:
            self.model.text_encoder.cuda()
            prompt = "A video recorded from a robot's point of view executing the following instruction: " + current.instruction
            self.contexts[current.instruction] = tuple(v.detach() for v in self.model.encode_prompt(prompt))
            self.model.text_encoder.cpu()
            torch.cuda.empty_cache()
        context, mask = self.contexts[current.instruction]
        return x, proprio, context, mask

    @torch.inference_mode()
    def reconstruct(self, current):
        x, _, _, _ = self.prepare(current)
        latents = self.model._encode_input_image_latents_tensor(x)
        return np.stack([np.array(f) for f in self.model._decode_latents(latents)])

    @torch.inference_mode()
    def generate(self, current, seed):
        x, proprio, context, mask = self.prepare(current)
        m = self.model
        context, mask = m._append_proprio_to_context(context=context, context_mask=mask, proprio=proprio)
        anchor_full = m._encode_input_image_latents_tensor(x)
        # The published video objective is trained on average-pooled LATENTS.
        # Sample in that exact latent space; decoding gives 112x224 native output.
        anchor, _ = m._maybe_downsample_video_latents_for_backbone(anchor_full)
        generator = torch.Generator(device="cpu").manual_seed(seed)
        latent_t = (len(self.frame_indices)-1)//m.vae.temporal_downsample_factor+1
        z = torch.randn((1,anchor.shape[1],latent_t,*anchor.shape[-2:]), generator=generator, dtype=torch.float32).cuda().to(m.torch_dtype)
        z[:,:,0:1] = anchor
        ts, deltas = m.infer_video_scheduler.build_inference_schedule(num_inference_steps=self.steps, device=m.device, dtype=z.dtype)
        for t, delta in zip(ts,deltas):
            v = m._predict_video_only(latents_video=z, timestep_video=t[None], context=context, context_mask=mask, action=None, fuse_vae_embedding_in_latents=bool(m.video_expert.fuse_vae_embedding_in_latents), apply_spatial_downsample=False, restore_spatial_resolution=False)
            z = m.infer_video_scheduler.step(v,delta,z)
            z[:,:,0:1] = anchor
        return np.stack([np.array(f) for f in m._decode_latents(z)])

    @torch.inference_mode()
    def action(self, current, seed):
        x, proprio, context, mask = self.prepare(current)
        result = self.model.infer_action(prompt=None, input_image=x, action_horizon=32, proprio=proprio, context=context, context_mask=mask, seed=seed, num_inference_steps=10)
        actions = result["action"].detach().float().cpu()
        return self.processor.normalizer.normalizers["action"]["default"].backward(actions).numpy()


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
