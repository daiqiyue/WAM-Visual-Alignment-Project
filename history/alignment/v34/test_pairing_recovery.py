"""Preservation and exclusion tests for the narrowly scoped recovery rule."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from .pairing_recovery import KNOWN_NODE, qualify, recover


class PairingRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        root = Path(self.directory.name)
        self.base, self.assets = root / 'v35', root / 'assets'
        self.runtime = self.base / 'evaluation/projected/shard0'
        self.trial = self.assets / 'rollouts/projected/clean/case0'
        self.runtime.mkdir(parents=True)
        self.trial.mkdir(parents=True)
        self.failure = dict(key='eval_projected_0', job=123, state='FAILED', exit_code='1:0')
        self.scheduler = dict(state='FAILED', exit_code='1:0', node=KNOWN_NODE)
        self.write(self.base / 'jobs.json', dict(eval_projected_0=123, projected_to20000=456))
        self.write(self.base / 'training_plan.json', dict(identity_sha256='plan', evaluation=dict(cases=[dict(case_id='case0', suite='clean')])))
        self.write(self.base / 'evaluation_models.json', dict(models=dict(projected=dict(sha256='checkpoint'))))
        self.write(self.runtime / 'status.json', dict(status='infrastructure_error', completed_trials=0, results=[],
            error="AssertionError: ('Different paired initial state/input', 'case0')", job_id='123',
            plan_sha256='plan', checkpoint_sha256='checkpoint'))
        self.write(self.trial / 'metadata.json', dict(steps=0, success=None, termination_reason='exception'))
        self.write(self.trial / 'raw_initial_state_guard.json', dict(passed=True))
        np.save(self.trial / 'actions.npy', np.asarray([]))
        (self.trial / 'old_video.mp4').write_bytes(b'preserved-infrastructure-video')

    @staticmethod
    def write(path, value):
        path.write_text(json.dumps(value))

    def eligible(self):
        return qualify(self.base, self.failure, self.scheduler, self.assets)

    def test_actual_preservation_and_registry(self):
        self.assertIsNotNone(self.eligible())
        self.assertTrue(recover(self.base, self.failure, scheduler=self.scheduler, assets=self.assets))
        jobs = json.loads((self.base / 'jobs.json').read_text())
        self.assertNotIn('eval_projected_0', jobs)
        self.assertEqual(jobs['projected_to20000'], 456)
        self.assertEqual(jobs['failed_attempts'][0]['job'], 123)
        preserved = Path(jobs['failed_attempts'][0]['preserved_trial'])
        self.assertEqual((preserved / 'old_video.mp4').read_bytes(), b'preserved-infrastructure-video')
        self.assertFalse(self.runtime.exists())
        self.assertTrue((self.base / 'failures/paired_input_node_01010/123/evaluation/status.json').exists())

    def test_other_node_not_retried(self):
        self.scheduler['node'] = 'other-node'
        self.assertIsNone(self.eligible())
        self.assertTrue(self.trial.exists())

    def test_policy_outcome_not_retried(self):
        self.write(self.trial / 'metadata.json', dict(steps=520, success=False, termination_reason='520_step_limit'))
        self.assertIsNone(self.eligible())

    def test_nonempty_action_trace_not_retried(self):
        (self.trial / 'action_trace.jsonl').write_text('{"chunk":0}\n')
        self.assertIsNone(self.eligible())

    def test_different_model_not_retried(self):
        value = json.loads((self.runtime / 'status.json').read_text())
        value['checkpoint_sha256'] = 'different'
        self.write(self.runtime / 'status.json', value)
        self.assertIsNone(self.eligible())

    def test_nonzero_completed_prefix_not_automatically_retried(self):
        value = json.loads((self.runtime / 'status.json').read_text())
        value['completed_trials'] = 1
        value['results'] = [dict(case_id='completed_case')]
        self.write(self.runtime / 'status.json', value)
        self.assertIsNone(self.eligible())

    def test_bounded_retry(self):
        self.write(self.base / 'jobs.json', dict(eval_projected_0=123, failed_attempts=[
            dict(key='eval_projected_0', automatic_pairing_recovery=True)]))
        self.assertFalse(recover(self.base, self.failure, scheduler=self.scheduler, assets=self.assets))
        self.assertTrue(self.runtime.exists())
        self.assertTrue(self.trial.exists())


if __name__ == '__main__':
    unittest.main()
