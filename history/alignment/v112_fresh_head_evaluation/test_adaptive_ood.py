"""Check the capacity boundaries and storage contract for the unchanged evaluator."""
import json
import os
import unittest
from unittest.mock import Mock, patch

from v33.common import now, write

from . import adaptive_ood as adapter
from .common import checked_plan


class AdaptiveOOD(unittest.TestCase):
    def test_full_cap_when_space_allows(self):
        result = adapter.envelope(397_500_000_000, 45_000_000, 1_800_000_000, 600_000_000)
        self.assertEqual(result['own_asset_limit_bytes'], 600_000_000)
        self.assertLessEqual(result['used_bytes'] + result['anticipated_bytes'], adapter.LIMIT_BYTES)

    def test_reduced_cap_preserves_other_reservation(self):
        result = adapter.envelope(397_700_000_000, 45_000_000, 1_800_000_000, 600_000_000)
        self.assertEqual(result['own_asset_limit_bytes'], 535_000_000)
        self.assertEqual(result['selected_remaining_bytes'], 1_800_000_000)
        self.assertEqual(result['used_bytes'] + result['anticipated_bytes'], adapter.LIMIT_BYTES)

    def test_insufficient_space_fails_closed(self):
        with self.assertRaises(ValueError):
            adapter.envelope(397_750_000_000, 45_000_000, 1_800_000_000, 600_000_000)

    def test_same_lease_and_concurrency_under_adaptive_cap(self):
        build_budget = Mock()
        params = dict(limit=600_000_000, per_case=64_000_000, max_active=1)
        with patch.object(adapter, 'used_bytes', return_value=450_000_000):
            adapter.apply_budget_limit(build_budget, 535_000_000, ('base', 'assets'), params)
        build_budget.assert_called_once_with('base', 'assets', limit=535_000_000,
                                            per_case=64_000_000, max_active=1)
        with patch.object(adapter, 'used_bytes', return_value=480_000_000):
            with self.assertRaises(AssertionError):
                adapter.apply_budget_limit(build_budget, 535_000_000, ('base', 'assets'), params)

    def test_historical_storage_evidence_covers_all_locked_cases(self):
        execution, protocol = checked_plan()
        history = json.loads((adapter.BASE / 'historical_case_bytes.json').read_text())['measurements']
        case_ids = {case['case_id'] for case in protocol['cases'] if case['suite'] == 'plus'}
        rows = [row for row in history if row['case_id'] in case_ids]
        self.assertEqual(len(case_ids), 120)
        self.assertEqual(len(rows), 360)
        self.assertEqual({row['case_id'] for row in rows}, case_ids)
        self.assertLess(max(row['bytes'] for row in rows) * 2, execution['per_case_reservation_bytes'])


if __name__ == '__main__':
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(AdaptiveOOD)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    assert result.wasSuccessful()
    if os.environ.get('SLURM_JOB_ID'):
        write(adapter.BASE / f"adaptive_OOD_CPU_{os.environ['SLURM_JOB_ID']}.json", dict(
            utc=now(), tests=result.testsRun, status='passed_capacity_and_evaluator_budget_contracts',
            adaptive_sources=adapter.source_identity(), training_updates=0, new_rollouts=0))
