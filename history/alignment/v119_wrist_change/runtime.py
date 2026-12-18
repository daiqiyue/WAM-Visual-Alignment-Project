"""Only the auxiliary target weighting differs from wrist spatial alignment."""
from pathlib import Path

from v33.common import sha, write
from v117_wrist_spatial.runtime import Runtime as WristRuntime

from .objective import wrist_change_affinity


BASE = Path(__file__).resolve().parent


class Runtime(WristRuntime):
    def __init__(self, out, seed=0, inference=False):
        super().__init__(out, seed, inference=inference)
        self.initialization.update(model_family='native784_with_wrist_change_weighted_DINOv2',
                                   change_weighting='training loss only, frozen clean teacher',
                                   change_objective_sha256=sha(BASE/'objective.py'))
        write(Path(out)/'initialization.json', self.initialization)

    def auxiliary(self, features, targets):
        teacher, valid = targets
        return wrist_change_affinity(features[17], teacher, valid)
