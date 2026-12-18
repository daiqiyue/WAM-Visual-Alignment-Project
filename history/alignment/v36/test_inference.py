"""Guard the real deployment regression: removing the student actor input."""
import unittest
from types import SimpleNamespace
from torch import nn

from .inference import finish_loading


class InferenceContractTests(unittest.TestCase):
    def runtime(self, source):
        model = nn.Module()
        model.alignment_projector = nn.Linear(2, 2)
        model.current_semantic_readout = nn.Linear(2, 2)
        encoder = nn.Linear(2, 2).requires_grad_(False)
        return SimpleNamespace(model=model, teacher=None,
            online_encoder=SimpleNamespace(model=encoder) if source == 'online_current' else None)

    def test_distilled_actor_input_survives_deployment(self):
        runtime = self.runtime('distilled_current')
        original = runtime.model.alignment_projector
        result = finish_loading(runtime, 'distilled_current')
        self.assertIs(runtime.model.alignment_projector, original)
        self.assertTrue(result['alignment_projector_retained'])
        self.assertFalse(any(p.requires_grad for p in runtime.model.parameters()))

    def test_online_encoder_survives_without_unused_label_head(self):
        runtime = self.runtime('online_current')
        original = runtime.online_encoder
        finish_loading(runtime, 'online_current')
        self.assertIs(runtime.online_encoder, original)
        self.assertFalse(hasattr(runtime.model, 'alignment_projector'))

    def test_refuse_supervision_teacher_in_inference(self):
        runtime = self.runtime('distilled_current')
        runtime.teacher = object()
        with self.assertRaises(AssertionError):
            finish_loading(runtime, 'distilled_current')

    def test_missing_student_input_is_an_error(self):
        runtime = self.runtime('distilled_current')
        del runtime.model.alignment_projector
        with self.assertRaises(AssertionError):
            finish_loading(runtime, 'distilled_current')


if __name__ == '__main__':
    unittest.main()
