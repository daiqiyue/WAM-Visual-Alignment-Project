"""CPU regression for synthetic IPC scope and unchanged real-trial guards."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

from . import evaluate, evaluate_repair
from .evaluate import array_hash
from .common import BASE, now, sha, write


def main():
    current = SimpleNamespace(image=np.zeros((2, 2, 3), dtype=np.uint8),
        wrist_image=np.ones((2, 2, 3), dtype=np.uint8), proprio=np.array([1., 2.]), instruction='task')
    policy = evaluate_repair.Policy.__new__(evaluate_repair.Policy)
    policy.calls, policy.dest, policy.case_id, policy.arm = 0, None, None, 'projected'
    action = np.zeros((8, 7), dtype=np.float32)
    with TemporaryDirectory() as directory:
        root = Path(directory)
        with patch.object(evaluate_repair.NativePolicy, 'action', return_value=action), \
             patch.object(evaluate.np, 'load', side_effect=AssertionError('IPC must not read trial files')):
            with patch.object(evaluate_repair, 'ORIGINAL_IPC_TEST',
                side_effect=lambda p, out: dict(passed=np.array_equal(p.action(current, 7), action))):
                assert evaluate_repair.test_ipc_equivalence(policy, root)['passed']
            assert not policy.ipc_preflight_active
            with patch.object(evaluate_repair, 'ORIGINAL_IPC_TEST', side_effect=RuntimeError('test failure')):
                try:
                    evaluate_repair.test_ipc_equivalence(policy, root)
                except RuntimeError:
                    pass
                else:
                    raise AssertionError('Expected the synthetic test error')
            assert not policy.ipc_preflight_active
        try:
            policy.action(current, 7)
        except AssertionError:
            pass
        else:
            raise AssertionError('Missing trial context must fail outside explicit IPC scope')
        policy.dest, policy.case_id = root / 'trial', 'case'
        policy.dest.mkdir()
        state = np.array([3., 4.])
        np.save(policy.dest / 'initial_sim_state.npy', state)
        assets = root / 'assets'
        canonical = assets / 'canonical_starts/case.json'
        expected = dict(image_sha256=array_hash(current.image), wrist_sha256=array_hash(current.wrist_image),
            proprio_sha256=array_hash(current.proprio), instruction=current.instruction,
            post_warmup_simulator_state_sha256=array_hash(state))
        write(canonical, expected)
        with patch.object(evaluate, 'ASSETS', assets), \
             patch.object(evaluate_repair.NativePolicy, 'action', return_value=action) as native:
            assert np.array_equal(policy.action(current, 7), action)
            assert json.loads((policy.dest / 'canonical_start_guard.json').read_text())['passed']
            write(canonical, dict(expected, instruction='mismatched task'))
            try:
                policy.action(current, 7)
            except AssertionError:
                pass
            else:
                raise AssertionError('Mismatched real trial must fail its original canonical guard')
            assert native.call_count == 1
    result = dict(utc=now(), status='completed', device='cpu',
        synthetic_ipc_uses_native_action_without_trial_files=True, preflight_flag_restored_on_success_and_error=True,
        missing_trial_context_rejected=True, real_trial_guard_passes_matching_inputs=True,
        real_trial_guard_rejects_mismatch_before_native_action=True,
        test_source_sha256=sha(__file__), adapter_source_sha256=sha(evaluate_repair.__file__))
    write(BASE / 'failures/ipc_preflight_20261113/cpu_regression.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
