"""The aligned coordinates are an obligatory input to the native action bridge."""
import copy
from pathlib import Path

import torch
from torch import nn

from v6.runtime import Runtime as ParentRuntime
from v6.readout import LAYERS, tensor_digest
from v6.teachers import PatchTeacher
from v33.common import ROOT, digest, write

BASE = ROOT / 'alignment/v39'
ARMS = ('semantic_control', 'semantic_theia')


class Runtime(ParentRuntime):
    def __init__(self, out, mode, seed=0, inference=False):
        assert mode in ARMS
        # This creates the exact native random actor, video LoRA and H8 projector;
        # inference=True suppresses the unused parent label teacher only.
        super().__init__(out, 'agra_theia', seed, inference=True)
        parent = copy.deepcopy(self.initialization)
        self.mode = mode
        self.teacher = None
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(39000 + seed)
            torch.cuda.manual_seed_all(39000 + seed)
            self.model.action_model.bridge.input = nn.Sequential(
                nn.LayerNorm(768), nn.Linear(768, 256)).float().cuda()
        if mode == 'semantic_theia' and not inference:
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                self.teacher = PatchTeacher('theia')
        self.initial_head_sha256 = tensor_digest(self.model.action_model)
        self.initialization = dict(parent, mode=mode,
            parent_action_and_bridge_sha256=parent['initial_action_and_bridge_sha256'],
            initial_action_and_bridge_sha256=self.initial_head_sha256,
            initial_projector_sha256=tensor_digest(self.model.alignment_projector),
            parent_runtime='v6.Runtime agra_theia, freshly constructed; no learned actor checkpoint',
            action_parameters=sum(p.numel() for p in self.model.action_model.parameters()),
            action_trainable_parameters=sum(p.numel() for p in self.model.action_model.parameters() if p.requires_grad),
            bridge='shared Theia-coordinate P: LN2048->Linear768; LN768->256; native four spatial blocks; output2048',
            action_memory_path='all eight video depths -> shared P -> shared native compact bridge -> native action DiT',
            projector_retained_for_inference=True, label_teacher_online=False,
            alignment_weight=.1 if mode == 'semantic_theia' else 0.,
            architecture_pair='identical semantic_control and semantic_theia, including trainable P',
            RGB_future_target_limitation='RGB+2 is representative of compressed latent RGB[2,4,6,8]',
            method_claim='experimental action-visible bottleneck; not original AGRA/S-VAM reproduction')
        assert self.initialization['action_parameters'] == self.initialization['action_trainable_parameters']
        write(Path(out) / 'parent_construction_initialization.json', parent)
        write(Path(out) / 'initialization.json', self.initialization)
        self.model.eval()

    def memories(self, features, current):
        # No label/teacher/true future is accepted by this function.
        with torch.autocast('cuda', dtype=torch.bfloat16):
            coordinates = [self.model.alignment_projector(features[layer]) for layer in LAYERS]
            assert all(x.shape == (1, 784, 768) for x in coordinates)
            return self.model.action_model.bridge(coordinates)

    @torch.no_grad()
    def predict_action(self, current, seed):
        if self.teacher is None:
            return super().predict_action(current, seed)
        original = self.teacher.targets

        def forbidden(*args, **kwargs):
            raise AssertionError('Loss-only label teacher called during native action sampling')

        self.teacher.targets = forbidden
        try:
            answer = super().predict_action(current, seed)
        finally:
            self.teacher.targets = original
        write(self.out_for_checks / 'inference_without_label_teacher.json', dict(passed=True,
            native_four_step_sampling=True, teacher_targets_never_called=True,
            projected_coordinates_retained=True))
        return answer
