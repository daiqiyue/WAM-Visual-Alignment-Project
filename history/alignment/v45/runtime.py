"""Only the training patch weights change; the native actor path is inherited."""
import json
from pathlib import Path
import torch
from v10.runtime import WarmRuntime
from v34.losses import flatten_groups
from v33.common import ROOT, digest, sha, write

BASE = ROOT / 'alignment/v45'


def plan():
    value = json.loads((BASE / 'training_plan.json').read_text())
    assert value['identity_sha256'] == digest({k: v for k, v in value.items() if k != 'identity_sha256'})
    for name, expected in value['sources'].items():
        assert sha(ROOT / name) == expected, name
    return value


def weights_from_pixels(pixels, valid=True):
    assert pixels.shape == (2, 3, 224, 224) and pixels.device.type == 'cpu'
    score = (pixels[1] - pixels[0]).float().square().mean(0).reshape(14, 16, 14, 16).mean(dim=(1, 3))
    clipped = torch.clamp(score, max=torch.quantile(score, .9))
    fallback = float(clipped.mean()) < 1e-8 or not valid
    external = torch.ones_like(clipped) if fallback else .5 + .5 * clipped / clipped.mean()
    groups = torch.ones(1, 2, 2, 196)
    groups[0, :, 0] = external.flatten()[None]
    assert abs(float(external.mean()) - 1) < 1e-5 and float(external.min()) >= .5
    return flatten_groups(groups).detach(), dict(fallback_uniform=fallback, RGB_motion_mean=float(score.mean()),
        external_min=float(external.min()), external_max=float(external.max()), external_mean=float(external.mean()),
        wrist_uniform=True, both_time_groups_same_external_map=True, new_RNG_draws=0)


class Runtime(WarmRuntime):
    def __init__(self, out, mode='warm_theia', seed=0, inference=False, arm='motion'):
        identity = plan()
        super().__init__(out, mode, seed, inference=inference, alignment_layer=17)
        self.v34_arm = 'patch'
        self.motion_arm = arm
        assert arm in ['zero', 'motion']
        self.initialization.update(v45_plan_sha256=identity['identity_sha256'], v45_arm=arm,
            only_method_change='loss-only external-camera spatial saliency weights; original actor/teacher unchanged',
            weight_teacher_and_future_not_action_inputs=True)
        assert self.initial_head_sha256 == identity['initial_action_and_bridge_sha256']
        write(Path(out) / 'initialization.json', self.initialization)

    def loss_weights(self, item, data):
        if self.motion_arm == 'zero':
            return torch.ones(1, 784, device='cuda'), dict(uniform_control=True, new_RNG_draws=0)
        assert self.teacher is not None and self.teacher.processor is not None
        _, frames = data.episode(item['episode_index'])
        first = item['current_index']; second = min(first + 2, len(frames['image']) - 1)
        pixels = self.teacher.processor(images=[frames['image'][first], frames['image'][second]], return_tensors='pt')['pixel_values']
        weights, details = weights_from_pixels(pixels, bool(item['future_valid'][0]))
        return weights.cuda(), details
