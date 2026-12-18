"""Same C0 native head/LoRA/eight residual readers as the existing Theia-H17 arm."""
import json
from pathlib import Path
import torch
from v10.runtime import WarmRuntime as Parent
from .common import BASE, plan, write
from .losses import temporal_delta


class Runtime(Parent):
    def __init__(self, out, mode='warm_theia', seed=0, inference=False, calibration=False, arm='delta'):
        identity = plan()
        super().__init__(out, mode, seed, inference=inference, alignment_layer=17)
        self.v34_arm = 'patch'
        self.delta_floors = None
        if not calibration:
            values = json.loads((BASE / 'calibration.json').read_text())
            assert values['status'] == 'completed' and values['plan_sha256'] == identity['identity_sha256']
            self.delta_floors = values['target_RMS_floor_per_camera']
        self.initialization.update(v44_plan_sha256=identity['identity_sha256'],
            experiment='same originalC0 warmhead/LoRA/readers; added loss-only temporal-difference target',
            teacher_alignment_layer=17, delta_floors=self.delta_floors,
            additional_modules=False, calibration_only=calibration, v44_arm=arm)
        write(Path(out) / 'initialization.json', self.initialization)

    def delta_loss(self, features, target, future_valid):
        assert self.delta_floors is not None
        with torch.autocast('cuda', dtype=torch.bfloat16):
            pred = self.model.alignment_projector(features[17])
        return temporal_delta(pred, target, future_valid, self.delta_floors)
