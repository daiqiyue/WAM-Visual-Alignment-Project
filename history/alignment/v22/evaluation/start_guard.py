"""Current start only: fail before any policy action, independent of rewards."""
import hashlib
import json
from pathlib import Path
import numpy as np


class CanonicalStartMismatch(RuntimeError):
    pass


def first_input(current):
    return dict(image_sha256=hashlib.sha256(current.image.tobytes()).hexdigest(),
                wrist_sha256=hashlib.sha256(current.wrist_image.tobytes()).hexdigest(),
                proprio_sha256=hashlib.sha256(current.proprio.tobytes()).hexdigest(),
                instruction=current.instruction)


def guarded_policy(base, canonical):
    class GuardedPolicy(base):
        def action(self, current, seed):
            if self.calls == 0 and self.dest is not None:
                dest = Path(self.dest)
                expected = canonical[dest.name]
                observed = first_input(current)
                # Native renderers save this after warmup, before sending action0.
                state_path = dest / 'initial_sim_state.npy'
                physics_exact = state_path.is_file() and np.array_equal(
                    np.load(state_path, allow_pickle=False), np.load(expected['initial_state'], allow_pickle=False))
                inputs_exact = observed == expected['first_input']
                result = dict(passed=bool(inputs_exact and physics_exact),
                    case_id=dest.name, current_observation_only=True, before_first_policy_action=True,
                    policy_calls_before=self.calls, first_input_exact=inputs_exact,
                    initial_physics_exact=bool(physics_exact), expected=expected['first_input'], observed=observed,
                    reference_metadata=expected['metadata'], future_information_accessed=False,
                    RNG_operations=0, policy_outcome_consulted=False)
                (dest / 'first_input.json').write_text(json.dumps(observed, indent=2) + '\n')
                (dest / 'canonical_start_guard.json').write_text(json.dumps(result, indent=2) + '\n')
                if not result['passed']:
                    raise CanonicalStartMismatch('Noncanonical initial observation or physics; no policy action issued: ' + dest.name)
            return super().action(current, seed)
    return GuardedPolicy
