"""CPU-test a resource-only amendment before touching pending jobs."""
import json,os,tempfile,unittest
from pathlib import Path
from v33.common import ROOT,sha,digest,write,now
from ..common import BASE as EVALUATION,checked_plan
from ..budget import Budget
from .common import BASE,MIN_ASSETS,MAX_ASSETS,PER_CASE,SAFETY,envelope,budget_factory


class Contracts(unittest.TestCase):
    def test_old_measured_clean_byte_envelope(self):
        old=json.loads((EVALUATION/'historical_case_bytes.json').read_text())
        rows=[r for r in old['measurements'] if r['case_id'].startswith('clean_')]
        self.assertEqual(len(rows),60);maximum=max(r['bytes'] for r in rows)
        self.assertGreaterEqual(PER_CASE,2*maximum+1000000)
        self.assertGreaterEqual(MIN_ASSETS,19*maximum+5000000+PER_CASE)

    def test_entire_original_reservation_is_preserved(self):
        result=envelope(396800000000,400000000,3503000000)
        self.assertEqual(result['remaining_original_main_and_v110_reservation_bytes'],3103000000)
        self.assertEqual(result['own_asset_limit_bytes'],MAX_ASSETS)
        self.assertLessEqual(result['used_bytes']+result['anticipated_bytes'],400000000000)
        with self.assertRaises(AssertionError):envelope(399990000000,400000000,3503000000)
        with self.assertRaises(AssertionError):envelope(400000000001,4000000000,3503000000)

    def test_only_lease_parameters_change(self):
        with tempfile.TemporaryDirectory(prefix='early_clean_budget_') as tmp:
            folder=Path(tmp);assets=folder/'assets';assets.mkdir()
            kwargs=dict(limit=200000000,per_case=64000000,max_active=1)
            budget=budget_factory(Budget,(folder/'ledger',assets),kwargs,MAX_ASSETS)
            self.assertEqual((budget.limit,budget.per_case,budget.max_active),(MAX_ASSETS,PER_CASE,1))
            with budget.trial('one'):
                with self.assertRaises(AssertionError):budget.acquire('two')
            self.assertEqual(kwargs,dict(limit=200000000,per_case=64000000,max_active=1))
            with self.assertRaises(AssertionError):budget_factory(Budget,(folder,assets),dict(kwargs,limit=600000000),MAX_ASSETS)

    def test_original_science_and_actual_eight_contracts_unchanged(self):
        original,protocol=checked_plan();proof=json.loads((EVALUATION/'CPU_completed.json').read_text())
        self.assertEqual(proof['tests'],8);self.assertEqual(proof['failures']+proof['errors'],0)
        self.assertEqual(proof['execution_plan_sha256'],original['identity_sha256'])
        self.assertEqual(len(protocol['cases']),140);self.assertEqual(original['fixed_checkpoint_step'],20000)
        self.assertEqual(original['minimum_clean_successes_for_OOD'],18)
        self.assertFalse(original['automatic_OOD_submission'])
        # The unmodified original admission calls pinned_model before capacity.
        source=(EVALUATION/'admit.py').read_text()
        self.assertLess(source.index("model=pinned_model('fresh_head')"),source.index('result=capacity('))


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES');original,_=checked_plan()
    assert not (BASE/'execution_plan.json').exists()
    sources={str(path.relative_to(ROOT)):sha(path) for path in BASE.iterdir() if path.suffix in ['.py','.sbatch']}
    for path in [EVALUATION/'execution_plan.json',EVALUATION/'CPU_completed.json',EVALUATION/'historical_case_bytes.json',ROOT/'alignment/v107_action_key_main/plan.json']:
        sources[str(path.relative_to(ROOT))]=sha(path)
    manifest=dict(utc=now(),science_plan_sha256=original['identity_sha256'],sources=sources,
        role='Resource-only earlier clean scheduling, not a new policy or scientific experiment',
        retained='Same final20k/CPUproof, same20cases/RNG/model/protocol/guards and18/20OODthreshold',
        changes='Remove unrelated main-completion wait only if full current usage + remaining originalmain/v110 envelope + own85..90MB +5MBsafety fits400GB; one16MB clean lease',
        minimum_asset_bytes=MIN_ASSETS,maximum_asset_bytes=MAX_ASSETS,safety_bytes=SAFETY,
        per_case_reservation_bytes=PER_CASE,OOD_allowed=False,policy_or_training_sources_modified=False)
    manifest['identity_sha256']=digest(manifest);write(BASE/'execution_plan.json',manifest)
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Contracts))
    assert result.wasSuccessful()
    write(BASE/'CPU_completed.json',dict(status='completed_early_clean_resource_CPU_contracts',CPU_job=os.environ['SLURM_JOB_ID'],
        amendment_sha256=manifest['identity_sha256'],tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),
        original_science_sources_checked=True,actual_capacity='not measured until verified headfinal20k',new_rollouts=0,new_training_updates=0))


if __name__=='__main__':main()
