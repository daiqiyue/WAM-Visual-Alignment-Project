"""Check copy-before-release guarantees using disposable /tmp fixtures only."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from . import migrate_storage as migration

class Tests(unittest.TestCase):
    def row(self,source,target):
        s=source.stat()
        return dict(source=str(source),destination=str(target),relative=source.name,
                    bytes=s.st_size,allocated_bytes=s.st_blocks*512,inode=s.st_ino,
                    mtime_ns=s.st_mtime_ns,kind='disposable_test')

    def test_verified_copy_release_and_idempotence(self):
        with tempfile.TemporaryDirectory(prefix='v6-migration-test-') as temp:
            root=Path(temp);source=root/'source.pt';target=root/'shared/target.pt'
            data=b'verified research weights'*1000;source.write_bytes(data)
            row=self.row(source,target)
            with patch.object(migration,'log'):
                result=migration.relocate(row)
                self.assertEqual(result['status'],'linked')
                self.assertTrue(source.is_symlink())
                self.assertEqual(target.read_bytes(),data)
                self.assertEqual(source.read_bytes(),data)
                self.assertEqual(migration.relocate(row)['status'],'already_linked')

    def test_conflicting_destination_preserves_both(self):
        with tempfile.TemporaryDirectory(prefix='v6-migration-test-') as temp:
            root=Path(temp);source=root/'source.pt';target=root/'target.pt'
            source.write_bytes(b'original');target.write_bytes(b'conflict')
            with patch.object(migration,'log'),self.assertRaises(AssertionError):
                migration.relocate(self.row(source,target))
            self.assertFalse(source.is_symlink())
            self.assertEqual(source.read_bytes(),b'original')
            self.assertEqual(target.read_bytes(),b'conflict')

    def test_source_changed_after_plan_is_not_released(self):
        with tempfile.TemporaryDirectory(prefix='v6-migration-test-') as temp:
            root=Path(temp);source=root/'source.pt';target=root/'target.pt'
            source.write_bytes(b'original');row=self.row(source,target)
            source.write_bytes(b'changed source')
            with patch.object(migration,'log'),self.assertRaises(AssertionError):
                migration.relocate(row)
            self.assertFalse(source.is_symlink())
            self.assertFalse(target.exists())

def main():
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    (Path(__file__).resolve().parent/'evidence/storage_safety_tests.json').write_text(
        json.dumps(dict(passed=result.wasSuccessful(),tests=result.testsRun,errors=len(result.errors),failures=len(result.failures)),indent=2))
    if not result.wasSuccessful():raise SystemExit(1)

if __name__=='__main__':main()
