"""Exercise duplicate-submission and real-outcome preservation boundaries."""
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import submit_evaluation as submission
from .evaluate import validate_result


class SubmissionTests(unittest.TestCase):
    def test_success_never_submits_twice(self):
        with TemporaryDirectory() as folder, patch.object(submission, 'BASE', Path(folder)), \
             patch.object(submission.subprocess, 'run', return_value=SimpleNamespace(returncode=0, stdout='123\n', stderr='')) as call:
            jobs = {}
            self.assertTrue(submission.submit(jobs, 'online_current', 0))
            self.assertEqual(jobs, {'online_current_shard0': 123})
            with self.assertRaises(AssertionError):
                submission.submit(jobs, 'online_current', 0)
            self.assertEqual(call.call_count, 1)
            receipt = json.loads((Path(folder) / 'evaluation_submission_receipts/online_current_shard0.json').read_text())
            self.assertEqual(receipt['status'], 'submitted')

    def test_ambiguous_receipt_must_not_retry(self):
        with TemporaryDirectory() as folder, patch.object(submission, 'BASE', Path(folder)), \
             patch.object(submission.subprocess, 'run', side_effect=subprocess.TimeoutExpired('sbatch', 90)) as call:
            with self.assertRaises(subprocess.TimeoutExpired):
                submission.submit({}, 'online_current', 0)
            with self.assertRaises(AssertionError):
                submission.submit({}, 'online_current', 0)
            self.assertEqual(call.call_count, 1)

    def test_definitive_capacity_failure_can_retry_and_is_preserved(self):
        failed = SimpleNamespace(returncode=1, stdout='', stderr='QOSMaxSubmitJobPerUserLimit')
        success = SimpleNamespace(returncode=0, stdout='456\n', stderr='')
        with TemporaryDirectory() as folder, patch.object(submission, 'BASE', Path(folder)), \
             patch.object(submission.subprocess, 'run', side_effect=[failed, success]):
            jobs = {}
            self.assertFalse(submission.submit(jobs, 'online_current', 0))
            self.assertFalse(jobs)
            self.assertTrue(submission.submit(jobs, 'online_current', 0))
            self.assertEqual(len(list((Path(folder) / 'evaluation_submission_receipts').glob('*capacity_failure*'))), 1)


class OutcomeTests(unittest.TestCase):
    def setup_trial(self, folder):
        destination = Path(folder)
        model = dict(arm='online_current', sha256='checkpoint')
        case = dict(case_id='case', spec=dict(init_state_id=7))
        plan = dict(identity_sha256='protocol')
        (destination / 'trial_contract.json').write_text(json.dumps(dict(arm=model['arm'],
            case_id=case['case_id'], spec=case['spec'], checkpoint_sha256=model['sha256'],
            protocol_sha256=plan['identity_sha256'])))
        trace = [dict(chunk=i, counter_before=i, video_seed=7 + i, action_seed=8 + i,
                      all_finite=True, shape=[8, 7]) for i in range(2)]
        (destination / 'action_trace.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in trace))
        (destination / 'reset.json').write_text(json.dumps(dict(counter=0, reference_cache_entries_after=0, RNG_seed=7)))
        for name in ['canonical_start_guard.json', 'raw_initial_state_guard.json']:
            (destination / name).write_text(json.dumps(dict(passed=True)))
        result = dict(status='completed', success=False, reset_and_all_chunk_seeds_verified=True, steps=16)
        return destination, result, case, model, plan

    def test_completed_policy_failure_is_a_valid_outcome(self):
        with TemporaryDirectory() as folder:
            validate_result(*self.setup_trial(folder))

    def test_rng_shift_is_invalid_even_for_a_successful_trial(self):
        with TemporaryDirectory() as folder:
            args = self.setup_trial(folder)
            path = Path(folder) / 'action_trace.jsonl'
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            rows[1]['action_seed'] += 1
            path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
            args[1]['success'] = True
            with self.assertRaises(AssertionError):
                validate_result(*args)

    def test_missing_chunk_does_not_become_a_policy_failure(self):
        with TemporaryDirectory() as folder:
            args = self.setup_trial(folder)
            args[1]['steps'] = 24
            with self.assertRaises(AssertionError):
                validate_result(*args)


if __name__ == '__main__':
    unittest.main()
