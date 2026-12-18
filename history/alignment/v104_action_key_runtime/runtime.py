"""Original native784 policy, with auxiliary loss on its actual action keys.

Parent optimizer/update/checkpoint code can be reused without changing action
FM, video FM, trainable parameter names, action positions, noise or sampler.
Full-C0 GPU update and restore qualification remains required before training.
"""
from pathlib import Path
from v33.common import ROOT, sha, write
from v98_native_relation_qualification.runtime import Runtime as NativeRuntime
from .capture import actual_keys, first_repeat
from .objective import key_relation_loss


class Runtime(NativeRuntime):
    def __init__(self, out, arm, seed=0, inference=False):
        super().__init__(out, arm, seed, inference=inference)
        self._action_key_outputs = None
        here = Path(__file__).parent
        self.initialization.update(
            relation_source='v104 actual eight frozen to_k outputs from the native action FM forward; temperature0.1 bidirectional KL',
            relation_time_groups=[[0], [2, 4, 6, 8]],
            relation_camera_order=['external', 'wrist'],
            key_projection_location='Concatenated channels before attention-head reshape; not query-conditioned attention weights',
            auxiliary_reaches='Actual per-reader memory/bridges and video LoRA; frozen keys, no independent learned loss projector',
            action_key_sources={str((here / name).relative_to(ROOT)): sha(here / name)
                                for name in ('capture.py', 'objective.py', 'runtime.py')})
        write(Path(out) / 'initialization.json', self.initialization)

    def action_loss(self, memories, item):
        assert self._action_key_outputs is None, 'Consume auxiliary/cache before another FM forward'
        repeats = int(self.adapter.config.trainer.repeated_diffusion_steps)
        with actual_keys(self.model.action_model, repeats=repeats) as observed:
            loss = super().action_loss(memories, item)
        self._action_key_outputs = first_repeat(observed)
        return loss

    def auxiliary(self, features, targets):
        assert self._action_key_outputs is not None, 'Alignment must read the same action FM forward'
        keys = self._action_key_outputs
        try:
            if self.arm == 'none':
                assert targets is None or isinstance(targets, tuple)
                return features[17].float().sum() * 0
            current, future, valid, _ = targets
            return key_relation_loss(keys, current, future[:, 0], valid[:, 0], self.arm)
        finally:
            self._action_key_outputs = None

    def predict_action(self, current, seed):
        assert self._action_key_outputs is None, 'Unconsumed training graph before inference'
        return super().predict_action(current, seed)
