"""Native policy, with paired starts in this new evaluation's own asset folder."""
import json
import numpy as np
from v7.evaluate import Policy as OriginalPolicy
from v33.evaluate import array_hash
from .common import ASSETS, write


class Policy(OriginalPolicy):
    def __init__(self, runtime, arm):
        super().__init__(runtime)
        self.arm, self.case_id = arm, None

    def action(self, current, seed):
        # Native IPC preflight intentionally has no simulator destination.
        if self.calls == 0 and self.dest is not None:
            state = np.load(self.dest / 'initial_sim_state.npy', allow_pickle=False)
            actual = dict(image_sha256=array_hash(current.image), wrist_sha256=array_hash(current.wrist_image),
                          proprio_sha256=array_hash(current.proprio), instruction=current.instruction,
                          post_warmup_simulator_state_sha256=array_hash(state))
            path = ASSETS / 'canonical_starts' / (self.case_id + '.json')
            if self.arm == 'baseline' and not path.exists():
                write(path, actual)
            assert json.loads(path.read_text()) == actual, ('Paired start differs', self.case_id)
            write(self.dest / 'canonical_start_guard.json', dict(passed=True, canonical=str(path), actual=actual))
        return super().action(current, seed)
