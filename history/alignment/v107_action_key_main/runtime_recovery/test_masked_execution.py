"""CPU packaging checks; full-C0 behavior remains the original GPU cold proof."""
import json
import os
import unittest
from pathlib import Path
from v33.common import now, write
from .masked_execution import checked_amendment, add_provenance


class Contracts(unittest.TestCase):
    def test_frozen_science_and_execution_sources_and_terminal_disposition(self):
        amendment = checked_amendment()
        self.assertEqual(set(amendment['abandoned_original_jobs']), {'7177160', '7176963'})

    def test_completed_metadata_copied_not_mutated_and_status_kept(self):
        amendment = checked_amendment()
        original = dict(status='completed_action_key20000_GPU_pending_CPU', updates=20000)
        result = add_provenance(original, amendment)
        self.assertNotIn('execution_amendment', original)
        self.assertEqual(result['updates'], 20000)
        self.assertEqual(result['status'], original['status'])
        self.assertEqual(result['execution_amendment']['abandoned_original_jobs'], ['7177160', '7176963'])

    def test_non_result_writes_unchanged_and_resource_yield_remains_incomplete(self):
        amendment = checked_amendment()
        status = dict(status='running', step=17)
        self.assertIs(add_provenance(status, amendment), status)
        result = add_provenance(dict(status='resource_yielded_full_resume_not_completed', step=19000), amendment)
        self.assertEqual(result['status'], 'resource_yielded_full_resume_not_completed')
        self.assertEqual(result['step'], 19000)


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Contracts))
    write(Path(__file__).parent/'masked_diagnostic_review/adapter_CPU_result.json',
          dict(utc=now(), status='passed_execution_amendment_CPU' if result.wasSuccessful() else 'failed_execution_amendment_CPU',
               CPU_job=os.environ['SLURM_JOB_ID'], tests=result.testsRun, failures=len(result.failures), errors=len(result.errors),
               policy_GPU_updates=0, new_rollouts=0, actual_full_C0_GPU_behavior='not measured by this CPU test'))
    assert result.wasSuccessful()


if __name__ == '__main__':
    main()
