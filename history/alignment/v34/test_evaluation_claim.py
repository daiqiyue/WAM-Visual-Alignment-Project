import json
from pathlib import Path
import tempfile
import unittest

from .evaluation_claim import claim


class EvaluationClaimTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)

    def test_duplicate_cannot_enter(self):
        with claim(self.base, 'cross_view', 6) as first:
            with self.assertRaises(RuntimeError):
                with claim(self.base, 'cross_view', 6):
                    self.fail('Duplicate entered')
            self.assertEqual(json.loads((self.base / 'evaluation_claims/cross_view/shard6/owner.json').read_text()), first)

    def test_different_shards_remain_parallel(self):
        with claim(self.base, 'cross_view', 6):
            with claim(self.base, 'cross_view', 5):
                with claim(self.base, 'projected', 6):
                    pass

    def test_failure_releases_owned_claim(self):
        with self.assertRaises(ValueError):
            with claim(self.base, 'projected', 0):
                raise ValueError('Simulated infrastructure failure')
        with claim(self.base, 'projected', 0):
            pass

    def test_completed_status_is_preserved(self):
        path = self.base / 'evaluation/projected/shard0/status.json'
        path.parent.mkdir(parents=True)
        original = '{"status":"completed","completed_trials":20,"chunk_latency_seconds":[0.25]}'
        path.write_text(original)
        with self.assertRaises(RuntimeError):
            with claim(self.base, 'projected', 0):
                self.fail('Completed shard entered')
        self.assertEqual(path.read_text(), original)

    def test_invalid_path_is_rejected(self):
        with self.assertRaises(AssertionError):
            with claim(self.base, '../outside', 0):
                self.fail('Invalid path entered')


if __name__ == '__main__':
    unittest.main()
