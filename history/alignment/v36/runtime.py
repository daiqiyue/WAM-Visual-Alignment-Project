"""Preserve C0 and native action DiT; expose a current semantic readout."""
from pathlib import Path
import torch

from v10.runtime import WarmRuntime
from v6.readout import tensor_digest
from v6.teachers import PatchTeacher
from v33.common import sha, write
from wrappers.models import CurrentObservation
from .readout import CurrentSemanticReadout, arrange_current

BASE = Path(__file__).resolve().parent
SOURCES = ('online_current', 'distilled_current')


class Runtime(WarmRuntime):
    def __init__(self, out, source, seed=0, inference=False):
        assert source in SOURCES
        super().__init__(out, 'warm_theia', seed, inference=inference, alignment_layer=17)
        self.current_source = source
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(36000 + seed)
            torch.cuda.manual_seed_all(36000 + seed)
            self.model.current_semantic_readout = CurrentSemanticReadout().cuda()
        self.online_encoder = None
        if source == 'online_current':
            if self.teacher is not None:
                self.online_encoder = self.teacher
            else:
                with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                    self.online_encoder = PatchTeacher('theia')
        self.model.eval()
        self.initialization.update(v36_source=source,
            v36_initial_readout_sha256=tensor_digest(self.model.current_semantic_readout),
            v36_readout_parameters=sum(p.numel() for p in self.model.current_semantic_readout.parameters()),
            v36_sources={name: sha(BASE / name) for name in ['runtime.py', 'readout.py']},
            semantic_input='current external/wrist only; no real future',
            semantic_action_gradient='detached source; trainable common readout',
            future_memory='last392 tokens unchanged by the new readout',
            online_teacher_at_inference=source == 'online_current',
            alignment_projector_at_inference=source == 'distilled_current',
            original_action_architecture_normalization_sampling=True)
        write(Path(out) / 'initialization.json', self.initialization)

    @torch.no_grad()
    def current_semantics(self, features, current):
        assert isinstance(current, CurrentObservation)
        if self.current_source == 'online_current':
            assert self.online_encoder is not None
            return arrange_current(self.online_encoder.encode([current.image, current.wrist_image])).detach()
        assert self.current_source == 'distilled_current'
        with torch.autocast('cuda', dtype=torch.bfloat16):
            return self.model.alignment_projector(features[17][:, :392]).float().detach()

    def memories(self, features, current):
        original = super().memories(features, current)
        if self.current_source == 'native_probe':
            return original
        semantic = self.current_semantics(features, current)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            return self.model.current_semantic_readout(original, semantic)

    def train_mode(self):
        super().train_mode()
        self.model.current_semantic_readout.train()
