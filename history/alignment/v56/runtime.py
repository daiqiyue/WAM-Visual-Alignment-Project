"""Same policy and targets; reuse existing immutable clean teacher features."""
from pathlib import Path
from v50 import runtime as teacher_runtime
from v55.runtime import Runtime as QualifiedRuntime
from v55.cache_interface.teacher import ReadOnlyTheiaTeacher
from .common import execution_plan, write


class Runtime(QualifiedRuntime):
    def __init__(self, out, mode='warm_theia', seed=0, arm='motion_attention', inference=False):
        identity = execution_plan()
        previous = teacher_runtime.Teacher
        teacher_runtime.Teacher = ReadOnlyTheiaTeacher
        try:
            super().__init__(out, mode, seed, arm=arm, inference=inference)
        finally:
            teacher_runtime.Teacher = previous
        assert inference or self.teacher.model is None
        self.initialization.update(v56_execution_plan_sha256=identity['identity_sha256'],
            v56_teacher_transport='existing frozen Theia cache, RGB/identity/shape/dtype checked per miss; boundedRAM64; no live encoder or feature-file writes')
        write(Path(out) / 'initialization.json', self.initialization)
