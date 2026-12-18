"""Keep the warm Theia architecture; select only its auxiliary input layer."""
from pathlib import Path
import hashlib

from v7.runtime import WarmRuntime as OriginalWarmRuntime, write

BASE = Path(__file__).resolve().parent


class WarmRuntime(OriginalWarmRuntime):
    def __init__(self, out, mode, seed=0, inference=False, alignment_layer=17):
        assert mode == 'warm_theia', 'This experiment keeps the existing Theia teacher'
        assert alignment_layer in [8, 17]
        self.teacher_alignment_layer = alignment_layer
        super().__init__(out, mode, seed, inference=inference)
        self.initialization.update(
            teacher_alignment_layer=alignment_layer,
            teacher_layer_experiment='v10_independent_original_C0',
            v10_runtime_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        write(Path(out)/'initialization.json', self.initialization)

    def alignment_loss(self, features, target, future_valid):
        # The inherited loss expects key8. This private dictionary belongs only
        # to the auxiliary loss; memories() continues to receive the original
        # dictionary with every original depth and its native H17 tensor.
        auxiliary_features = dict(features)
        auxiliary_features[8] = features[self.teacher_alignment_layer]
        return super().alignment_loss(auxiliary_features, target, future_valid)
