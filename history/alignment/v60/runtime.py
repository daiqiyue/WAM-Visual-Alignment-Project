"""Same original actor/video/readers with a training-only kinematic label map."""
import json
from pathlib import Path
from v56.runtime import Runtime as CachedRuntime
from .common import ROOT, ARMS, plan, write


class Runtime(CachedRuntime):
    def __init__(self, out, mode='warm_theia', seed=0, arm='point_control', inference=False):
        assert arm in ARMS
        identity = plan()
        super().__init__(out, mode, seed, arm='point_control' if arm=='point_control' else 'uniform_attention', inference=inference)
        self.v60_arm = arm
        self.v60_attention_weight = identity['attention_weight']
        geometry = json.loads((ROOT / 'alignment/v58/results/summary.json').read_text())
        self.geometry_calibrations = None if inference else {str(c['train_task_index']): c for c in geometry['calibrations']}
        self.initialization.update(v60_plan_sha256=identity['identity_sha256'], v60_arm=arm,
            v60_attention_weight=identity['attention_weight'], v60_extra_policy_parameters=0,
            v60_geometry_future_proprio_loss_only=True, v60_additional_official_clean_camera_metadata=True)
        write(Path(out) / 'initialization.json', self.initialization)
