"""Input-only phase readout for the locked two-task continuation diagnostic."""
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "contact_deadline"
ROOT = HERE.parents[3]
TEAM = Path("/path/to/shared")
ASSETS = TEAM / "assets/cosmos_visual_alignment/object_binding_dec13"
FIT = ASSETS / "phase_visual_fit_CPU_7735591"
FEATURES = ASSETS / "phase_visual_features_CPU_7735469"
ARMS = ("pose", "visual", "relative_location")
SEEDS = (7, 11, 17)
FIRST = ("on", "porcelain_mug_1", "plate_1")
SECOND = {0: ("on", "white_yellow_mug_1", "plate_2"),
          1: ("on", "chocolate_pudding_1", "living_room_table_plate_right_region")}
STRIDE = 8
MAX_STEPS = 520


@dataclass
class ReleaseWindow:
    """Only commands already sent to the simulator update this state."""

    closing: int = 0
    opened: int = 0
    active: bool = False

    def advance(self, gripper):
        assert gripper in (-1, 1)
        if gripper == 1:
            self.closing += 1
            self.opened = 0
            self.active = False
        else:
            if self.opened == 0:
                self.active = self.closing >= STRIDE
            self.opened += 1
            self.closing = 0

    def eligible(self, step):
        return step % STRIDE == 0 and self.active and STRIDE <= self.opened <= 64


def pick_switch(samples, arm, threshold):
    previous = None
    for row in samples:
        if row["probs"][arm][0][1] >= threshold:
            key = row["step"] - row["open_age"]
            if previous == (row["step"] - STRIDE, key):
                return row["step"]
            previous = row["step"], key
        else:
            previous = None
    return None


def threshold_for_negative_rate(scores, episodes, rate=0.05):
    """Return the first score midpoint that meets the fixed false-alarm rate."""
    vals = np.asarray(scores, dtype=np.float64)
    assert vals.ndim == 1 and len(vals) and np.isfinite(vals).all() and 0 < rate < 1
    cnt = Counter(episodes)
    weights = np.array([1 / cnt[e] for e in episodes], dtype=np.float64)
    weights /= weights.sum()
    unique = np.unique(vals)
    options = np.r_[unique[0], (unique[1:] + unique[:-1]) / 2, 1.000001]
    for threshold in options:
        if weights[vals >= threshold].sum() <= rate:
            return float(threshold)
    raise AssertionError("negative-rate threshold should always exist")


def resize_views(first, second):
    """Restore the training raster scale before applying the frozen encoder."""
    images = np.stack((first, second))
    assert images.dtype == np.uint8 and images.shape in ((2, 128, 128, 3), (2, 256, 256, 3))
    if images.shape[1] == 128:
        return images
    values = images.reshape(2, 128, 2, 128, 2, 3).sum(axis=(2, 4), dtype=np.uint16)
    return ((values + 2) // 4).astype(np.uint8)


def inputs(proprio, task, roles, step):
    assert proprio.shape == (8,) and np.isfinite(proprio).all() and task in SECOND and 0 <= step <= MAX_STEPS
    labels = np.eye(len(roles))[[roles.index(role) for role in (FIRST, SECOND[task])]]
    common = np.r_[proprio, step / MAX_STEPS, np.eye(10)[task]]
    return np.c_[np.tile(common, (2, 1)), labels]


class FrozenGate:
    def __init__(self, config):
        import torch
        from torch import nn
        from transformers import Dinov2WithRegistersModel

        self.torch = torch
        self.device = torch.device("cuda")
        self.roles = tuple(tuple(role) for role in config["roles"])
        model, info = Dinov2WithRegistersModel.from_pretrained(config["teacher"], local_files_only=True,
                                                              output_loading_info=True)
        assert not any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"))
        self.model = model.eval().requires_grad_(False).to(self.device)
        self.projection = (torch.randn((768, 32), generator=torch.Generator().manual_seed(24601))
                           / (32 ** 0.5)).to(self.device)
        saved = torch.load(FIT / "heads.pt", weights_only=True, map_location="cpu")
        self.ensemble = {}
        for arm in ARMS:
            heads = []
            for seed in SEEDS:
                record = saved[f"{seed}/{arm}"]
                center, scale = (t.numpy() for t in record["normalization"])
                assert len(center) == 19 + len(self.roles) + (0 if arm == "pose" else 1024)
                backbone = nn.Sequential(nn.Linear(len(center), 96), nn.GELU())
                backbone.load_state_dict(record["network"])
                phase = nn.Linear(96, 2)
                phase.load_state_dict(record["phase"])
                predictor = nn.Sequential(backbone, phase).eval().requires_grad_(False)
                location = None
                if record["geometry_enabled"]:
                    location = nn.Linear(96, 6)
                    location.load_state_dict(record["location"])
                    location.eval().requires_grad_(False)
                heads.append((predictor, center, scale, location, record["geometry_norm"]))
            self.ensemble[arm] = heads

    def features(self, first, second):
        from torch.nn import functional as F

        torch = self.torch
        images = resize_views(first, second)
        x = torch.from_numpy(images).to(self.device).permute(0, 3, 1, 2).float() / 255
        x = F.interpolate(x, (224, 224), mode="bilinear", align_corners=False)
        mean = x.new_tensor([.485, .456, .406])[None, :, None, None]
        std = x.new_tensor([.229, .224, .225])[None, :, None, None]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hidden = self.model(pixel_values=(x - mean) / std).last_hidden_state
        grid = hidden[:, 1 + self.model.config.num_register_tokens:].float()
        assert grid.shape == (2, 256, 768)
        pooled = F.adaptive_avg_pool2d(grid.transpose(1, 2).reshape(2, 768, 16, 16), (4, 4))
        projected = F.layer_norm(pooled.flatten(2).transpose(1, 2), (768,)) @ self.projection
        return projected.reshape(1024).cpu().numpy().astype(np.float16).astype(np.float32)

    def score(self, first, second, pose, task, step):
        torch = self.torch
        with torch.inference_mode():
            prior = inputs(pose, task, self.roles, step)
            feature = self.features(first, second)
            visual = np.c_[prior, np.tile(feature, (len(prior), 1))]
            probs, points = {}, {}
            for arm, heads in self.ensemble.items():
                mats = prior if arm == "pose" else visual
                ensemble = []
                for predictor, center, scale, location, geo in heads:
                    latent = predictor[0](torch.from_numpy(((mats - center) / scale).astype(np.float32)))
                    ensemble.append(predictor[1](latent).sigmoid().numpy())
                    if location is not None:
                        value = location(latent).numpy() * geo[1].numpy() + geo[0].numpy()
                        points.setdefault(arm, []).append(value.reshape(2, 2, 3))
                probs[arm] = np.mean(ensemble, axis=0).tolist()
            return probs, {k: np.mean(v, axis=0).tolist() for k, v in points.items()}
