"""Keep the established native policy, adding a loss on its shared H17 path."""
from pathlib import Path

from v6.checkpoint import rng
from v7.runtime import WarmRuntime
from v33.common import ROOT, sha, write
from v34.verify_training import same_values
from v98_native_relation_qualification.runtime import update
from v113_grouped_patch_alignment.teacher import FrozenPatchTeacher

from .objective import spatial_affinity_loss
from .rng_isolation import isolated_rng

ARMS = ('none', 'spatial')
BASE = Path(__file__).resolve().parent


class Runtime(WarmRuntime):
    def __init__(self, out, arm, seed=0, inference=False):
        assert arm in ARMS
        super().__init__(out, 'warm_baseline', seed, inference=True)
        self.arm = arm
        self.initialization.update(spatial_arm=arm, model_family='native784_with_DINOv2_spatial_supervision',
            teacher_in_action_input=False, teacher_at_inference=False, added_policy_parameters=0,
            camera_order=['external', 'wrist'], rgb_groups=[[0], [2, 4, 6, 8]],
            sources={str((BASE / name).relative_to(ROOT)): sha(BASE / name)
                     for name in ('objective.py', 'runtime.py', 'rng_isolation.py')})
        if arm == 'spatial' and not inference:
            saved = rng()
            with isolated_rng():
                self.teacher = FrozenPatchTeacher('cuda')
            assert same_values(saved, rng())
        write(Path(out) / 'initialization.json', self.initialization)

    def auxiliary(self, features, targets):
        if self.arm == 'none':
            assert targets is None
            return features[17].float().sum() * 0
        teacher, valid = targets
        return spatial_affinity_loss(features[17], teacher, valid)


def train_step(runtime, data, index, optimizer, weight, diagnostic=False):
    row = update(runtime, data, index, optimizer, weight, diagnostic=diagnostic)
    row['spatial_affinity_MSE'] = row.pop('auxiliary_KL')
    return row
