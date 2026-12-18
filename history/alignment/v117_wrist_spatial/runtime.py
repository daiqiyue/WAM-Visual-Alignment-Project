"""Keep all native actor inputs and constrain the wrist path in training."""
from pathlib import Path

from v33.common import sha, write
from v114_dino_spatial_relation.runtime import Runtime as UniformRuntime

from .objective import wrist_affinity_loss

BASE = Path(__file__).resolve().parent


class Runtime(UniformRuntime):
    def __init__(self, out, seed=0, inference=False):
        super().__init__(out, 'spatial', seed, inference=inference)
        self.initialization.update(model_family='native784_with_wrist_DINOv2_spatial_supervision',
                                   supervised_camera='wrist', retained_actor_cameras=['external', 'wrist'],
                                   view_objective_sha256=sha(BASE / 'objective.py'))
        write(Path(out) / 'initialization.json', self.initialization)

    def auxiliary(self, features, targets):
        teacher, valid = targets
        return wrist_affinity_loss(features[17], teacher, valid)
