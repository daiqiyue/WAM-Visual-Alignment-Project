"""Frozen clean-trained geometry and pre-opening decision scores from current observations."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from continue_native import filehash, read
from gate import FIRST, SEEDS, inputs
from placement_fit import TEMP, model


@dataclass(frozen=True)
class ReceiverDecision:
    coordinate_inside_probability: float
    margin_inside_probability: float
    relative_xy_m: np.ndarray
    shortest_horizontal_correction_m: np.ndarray


class ReceiverReadout:
    """Use one shared visual descriptor and a common geometry correction in both arms."""

    def __init__(self, coordinates: Path, margin: Path, support: Path):
        import torch

        self.torch = torch
        self.coordinate_heads = self._load(coordinates, "{seed}", support)
        self.margin_heads = self._load(margin, "{seed}/region_margin", support)
        self.reference = {
            r["task"]: r["reference"]
            for r in read(support)["references"] if tuple(r["role"]) == FIRST and r["reference"]
        }
        assert self.reference.keys() == {0, 1}

    def _load(self, path, pattern, support):
        receipt = read(path / "verified.json")
        assert receipt["support"] == filehash(support)
        recovered = read(path / "independent.json")
        assert filehash(path / "verified.json") == recovered["parent"]
        assert filehash(path / "heads.pt") == receipt["heads"]
        saved = self.torch.load(path / "heads.pt", weights_only=True, map_location="cpu")
        ensemble = []
        for seed in SEEDS:
            record = saved[pattern.format(seed=seed)]
            center, scale = record["normalization"]
            with self.torch.random.fork_rng(devices=[]):
                net, _, loc = model(center.numel())
            net.load_state_dict(record["network"])
            loc.load_state_dict(record["location"])
            assert record["geometry_enabled"]
            ensemble.append((net.eval().requires_grad_(False), loc.eval().requires_grad_(False),
                             center.numpy(), scale.numpy(), record["geometry_norm"]))
        return ensemble

    def vectors(self, features, heads):
        torch = self.torch
        values = []
        with torch.inference_mode():
            for net, loc, center, scale, geom in heads:
                x = torch.from_numpy(((features - center) / scale).astype(np.float32))
                value = loc(net(x)) * geom[1] + geom[0]
                values.append(value.numpy()[..., :2])
        return np.asarray(values)

    def score_features(self, features, task):
        ref = self.reference[task]
        p = np.asarray(ref["center_m"])
        r = ref["radius_m"]
        xy = self.vectors(features, self.coordinate_heads)
        decision_xy = self.vectors(features, self.margin_heads)
        coordinate_margins = (r - np.linalg.norm(xy - p, axis=-1)) / TEMP
        decision_margins = (r - np.linalg.norm(decision_xy - p, axis=-1)) / TEMP
        sigmoid = lambda z: 1 / (1 + np.exp(-np.clip(z, -80, 80)))
        point = xy.mean(axis=0)
        offset = p - point
        distance = np.linalg.norm(offset)
        correction = offset * (1 - r / distance) if distance > r else np.zeros(2)
        assert np.isfinite(point).all() and np.isfinite(correction).all()
        return ReceiverDecision(float(sigmoid(coordinate_margins).mean()), float(sigmoid(decision_margins).mean()),
                                point, correction)

    def score(self, encoder, first, wrist, proprio, task, elapsed):
        """Read only the current images, current proprioception, task and elapsed command count."""
        role = inputs(proprio, task, encoder.roles, elapsed)[0]
        descriptor = encoder.features(first, wrist)
        return self.score_features(np.r_[role, descriptor], task)
