"""Unchanged warm action expert and H17 projector, new training condition only."""
from pathlib import Path
import hashlib
from v10.runtime import WarmRuntime
from v6.runtime import write

BASE = Path(__file__).resolve().parent


class Runtime(WarmRuntime):
    def __init__(self, out, mode='teacher_anchored', seed=0, inference=False):
        assert mode == 'teacher_anchored'
        super().__init__(out, 'warm_theia', seed, inference=inference, alignment_layer=17)
        self.mode = mode
        self.initialization.update(
            mode=mode, teacher_layer_experiment='v11_clean_teacher_augmented_student',
            action_training='half clean plus half v8-augmented FM; original clean video FM',
            auxiliary_target='frozen Theia on clean real RGB offsets0/2; only loss',
            auxiliary_student='H17 of the same augmented video forward read by action',
            v11_sources={name: hashlib.sha256((BASE / name).read_bytes()).hexdigest()
                         for name in ['runtime.py', 'objective.py', 'driver.py']})
        write(Path(out) / 'initialization.json', self.initialization)
