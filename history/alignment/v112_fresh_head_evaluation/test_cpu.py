"""Executed-artifact and source/reset/selection contracts, not GPU inference."""
import copy,csv,json,os,tempfile,unittest
from pathlib import Path
from collections import Counter
from types import SimpleNamespace
import numpy as np
from v33.common import ROOT,sha,write
from v94_parallel_predictive_evaluation.result_audit.audit import check_trial as original_check
from .common import BASE,TRAIN,checked_plan
from .selection import selected_record,adopt_cache_identity
from .policy import Policy
from .audit import check_trial,ah
from .inference import pinned_model
from .budget import Budget,used_bytes
from .timing import checked_seconds


def fixture():
    p=dict(updates=20000,identity_sha256='fixture',head_contract={'fixture':True},initial_head_sha256='initial')
    record=dict(step=20000,role='final20000',parameter_sha256='final',optimizer_exact_resume_available=True,
        restore=dict(parameters_exact=True,normalized_actions_exact=True,physical_actions_exact=True))
    r=dict(status='completed_fresh_head20000_GPU_pending_CPU',updates=20000,plan_sha256='fixture',head_contract=p['head_contract'],
        frozen_C0_encoder=True,online_teacher=False,visual_alignment_loss=None,
        initial_head_sha256='initial',final_head_sha256='final',
        qualification16=dict(retained_updates=16,FP32_parameters_optimizer_RNG_nextupdate_exact=True,
            actual8readers_memory_tokens=2352,frozen_C0_gradients_absent=True),
        validation_points=[dict(step=s,windows=142,episodes=71) for s in [0,1000,2500,5000,10000,15000,20000]],
        coverage=dict(unique_episodes=308,training_window_exposures=640000,action_noise_evaluations=2560000),
        checkpoint=record,resource_guard_checkpoints=0,
        cache=dict(windows=5000,episodes=308,validation_windows=142,validation_episodes=71,
            hidden_state_disk_writes=0,real_future_images_in_input=False,train_sha256='a'*64,validation_sha256='b'*64))
    return p,dict(status='completed_fresh_full_multilayer_head20000_GPU_CPU_verified',result=r)


class Contracts(unittest.TestCase):
    def test_fixed_case_identity_current_only_preflight(self):
        execution,protocol=checked_plan();cases=protocol['cases']
        old=json.loads((ROOT/'alignment/v110_key_selected_evaluation/evaluation_protocol.json').read_text())
        self.assertEqual(cases,old['cases']);self.assertEqual(len({c['case_id'] for c in cases}),140)
        self.assertEqual(Counter((c['suite'],c['category']) for c in cases),{('clean','Clean'):20,('plus','Light Conditions'):40,('plus','Background Textures'):40,('plus','Sensor Noise'):40})
        self.assertEqual(Counter(c['task_index'] for c in cases),{t:14 for t in range(10)})
        self.assertTrue(all(c['suite']=='clean' for c in cases[:20]))
        first=execution['preflight_current_input'];self.assertEqual(sha(first['path']),first['sha256'])
        canonical=json.loads(Path(cases[0]['canonical_start_reference']).read_text())
        with np.load(first['path'],allow_pickle=False) as item:
            self.assertEqual(set(item.files),{'image','wrist_image','proprio','instruction'})
            actual=dict(image_sha256=ah(item['image']),wrist_sha256=ah(item['wrist_image']),proprio_sha256=ah(item['proprio']),instruction=str(item['instruction'].item()))
        self.assertEqual(actual,{k:canonical[k] for k in actual})
        self.assertEqual(execution['minimum_clean_successes_for_OOD'],18)
        self.assertFalse(execution['automatic_OOD_submission'])

    def test_original_reset_counter_cache_and_RNG(self):
        rt=SimpleNamespace(mode='CPU_fixture',reference_cache={'stale':1});policy=Policy(rt,'fresh_head')
        policy.calls=8;a=policy.reset();draw=np.random.standard_normal(4)
        policy.calls=15;rt.reference_cache['second']=1;b=policy.reset()
        self.assertTrue(np.array_equal(draw,np.random.standard_normal(4)))
        self.assertEqual(policy.calls,0);self.assertFalse(rt.reference_cache)
        self.assertEqual(a['entries_cleared'],1);self.assertEqual(b['entries_cleared'],1)

    def test_final20k_not_resource_yield_or_score_selection(self):
        p,proof=fixture();self.assertEqual(selected_record(proof,p)['step'],20000)
        proof['result']['fake_OOD_best_checkpoint']=5000
        self.assertEqual(selected_record(proof,p)['step'],20000)
        for changes in [dict(status='resource_yielded_fresh_head_not_completed'),dict(updates=10000),dict(head_contract={'different':True})]:
            altered=copy.deepcopy(proof);altered['result'].update(changes)
            with self.assertRaises(AssertionError):selected_record(altered,p)
        proof['result']['resource_guard_checkpoints']=1;proof['result']['checkpoint']['optimizer_exact_resume_available']=False
        self.assertEqual(selected_record(proof,p)['step'],20000)

    def test_cache_metadata_adoption_is_not_future_input(self):
        _,proof=fixture();r=proof['result'];initial=dict(version='CPU_fixture',head={'same':True})
        actual=adopt_cache_identity(initial,r)
        self.assertNotIn('cache_identity',initial)
        self.assertEqual(actual['cache_identity'],dict(train='a'*64,validation='b'*64,windows=5000))
        for key,value in [('train_sha256','bad'),('real_future_images_in_input',True),('episodes',307)]:
            altered=copy.deepcopy(r);altered['cache'][key]=value
            with self.assertRaises(AssertionError):adopt_cache_identity(initial,altered)

    def test_partial_old_models_are_not_new_head_models(self):
        p,_=fixture()
        for name in ['alignment/v107_action_key_main/jobs.json','alignment/v106_action_key_qualification/completed.json']:
            with self.assertRaises((AssertionError,KeyError)):selected_record(json.loads((ROOT/name).read_text()),p)
        if not (TRAIN/'completed.json').exists():
            with self.assertRaises(FileNotFoundError):pinned_model('fresh_head')
        else:self.assertEqual(pinned_model('fresh_head')[1]['step'],20000)

    def test_actual_old_outcomes_cannot_be_relabelled(self):
        prior=ROOT/'alignment/v100_native_relation_evaluation/full_results/rollouts.csv'
        rows=list(csv.DictReader(prior.open()));_,protocol=checked_plan()
        old_protocol=json.loads((ROOT/'alignment/v99_native_relation_main/evaluation_protocol.json').read_text())
        for success in [0,1]:
            row=next(r for r in rows if r['suite']=='clean' and int(r['success'])==success)
            case=next(c for c in protocol['cases'] if c['case_id']==row['case_id']);dest=Path(row['metadata']).parent
            model=dict(arm=row['arm'],sha256=row['checkpoint_sha256'])
            self.assertEqual(original_check(dest,case,model,old_protocol['identity_sha256'],require_v94_observer=False)['success'],success)
            with self.assertRaises((AssertionError,KeyError)):check_trial(dest,case,model,old_protocol['identity_sha256'])

    def test_actual_old_case_bytes_cover_new_per_trial_reserve(self):
        execution,_=checked_plan()
        rows=list(csv.DictReader((ROOT/'alignment/v100_native_relation_evaluation/full_results/rollouts.csv').open()))
        self.assertEqual(len(rows),420)
        measured=[dict(case_id=row['case_id'],arm=row['arm'],bytes=used_bytes(Path(row['metadata']).parent)) for row in rows]
        maximum=max(v['bytes'] for v in measured)
        self.assertGreaterEqual(execution['per_case_reservation_bytes'],2*maximum+1000000)
        write(BASE/'historical_case_bytes.json',dict(role='Storage measurement only, no new outcome or score selection',
            cases=len(measured),maximum_bytes=maximum,per_case_reservation_bytes=execution['per_case_reservation_bytes'],measurements=measured))

    def test_unresolved_lease_and_unavailable_timing_retained(self):
        with tempfile.TemporaryDirectory(prefix='v112_budget_') as tmp:
            folder=Path(tmp);assets=folder/'assets';assets.mkdir();budget=Budget(folder/'ledger',assets,limit=1000000,per_case=100000,max_active=1)
            with budget.trial('one'):
                with self.assertRaises(AssertionError):budget.acquire('two')
            with self.assertRaisesRegex(RuntimeError,'interruption'):
                with budget.trial('failure'):raise RuntimeError('interruption')
            self.assertTrue(json.loads((budget.base/'budget.json').read_text())['active']['failure']['unresolved_exception'])
        self.assertIsNone(checked_seconds(dict(available=False,seconds=None,reason='valid_outcome_recovered_before_timing_commit'),65))
        with self.assertRaises(AssertionError):checked_seconds(dict(seconds=[float('nan')]),1)


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES');execution,_=checked_plan()
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Contracts))
    assert result.wasSuccessful();assert not (BASE/'CPU_completed.json').exists()
    write(BASE/'CPU_completed.json',dict(status='completed_fresh_head_evaluation_CPU_contracts',CPU_job=os.environ['SLURM_JOB_ID'],
        execution_plan_sha256=execution['identity_sha256'],tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),
        new_training_updates=0,new_rollouts=0,actual_GPU_deployment='not run',renderer='not run',IPC='not run',
        scope='Actual source/case/reset/oldartifact/byte-bound checks and synthetic final-selection/cache-metadata fixtures; not GPU or control proof'))


if __name__=='__main__':main()
