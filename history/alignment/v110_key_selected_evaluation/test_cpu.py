"""CPU contracts with actual canonical and historical action artifacts."""
import copy
import csv
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from collections import Counter
import numpy as np
from v33.common import ROOT,sha,write
from v94_parallel_predictive_evaluation.result_audit.audit import check_trial as original_check
from .common import BASE,TRAIN,checked_plan
from .budget import Budget,used_bytes
from .policy import Policy
from .inference import pinned_model
from .selection import selected_record
from .audit import check_trial,ah
from .timing import checked_seconds


def selection_fixture():
    p=dict(identity_sha256='CPU_fixture',updates=20000,save_steps=[5000,10000,15000,20000],common_initial_trainables_sha256='same_C0')
    records=[dict(step=step,role='milestone',receipt={},roundtrip=dict(parameters_optimizer_RNG_exact=True,physical_actions_exact=True)) for step in p['save_steps']]
    records.append(dict(step=7777,role='resource_resume_only',receipt={}))
    points=[dict(step=step,scope='full',mean_action_loss=loss) for step,loss in [(0,.1),(5000,.08),(7777,0.),(10000,.07),(15000,.07),(20000,.09)]]
    result=dict(updates=20000,qualification_prefix_updates=16,new_retained_updates_after_qualification=19984,
        common_initial_trainables_sha256='same_C0',cold_prefix16=dict(cold_next_update_twice_exact=True),
        teacher_removed_actions_exact=True,online_teacher=False,checkpoints=records,validation_points=points,
        selected_checkpoint=records[1],selected_evaluation_step=10000)
    proof=dict(status='completed_all3_action_key20000_GPU_CPU_verified',plan_sha256=p['identity_sha256'],
        model_total_updates_each=20000,qualification_prefix_inside_budget=True,
        new_retained_updates_after_qualification_all3=59952,
        results=[dict(copy.deepcopy(result),arm=arm) for arm in ['none','current','future']])
    return p,proof


class Contracts(unittest.TestCase):
    def test_actual_case_identity_and_no_future_preflight(self):
        execution,protocol=checked_plan();cases=protocol['cases']
        prior=json.loads((ROOT/'alignment/v99_native_relation_main/evaluation_protocol.json').read_text())
        self.assertEqual(cases,prior['cases'])
        self.assertEqual(len({c['case_id'] for c in cases}),140)
        self.assertEqual(Counter((c['suite'],c['category']) for c in cases),{('clean','Clean'):20,('plus','Light Conditions'):40,('plus','Background Textures'):40,('plus','Sensor Noise'):40})
        self.assertEqual(Counter(c['task_index'] for c in cases),{t:14 for t in range(10)})
        self.assertTrue(all(c['suite']=='clean' for c in cases[:20]))
        self.assertTrue(all(c['variant_previously_exposed'] and c['spec']['policy_seed']==7 and c['spec']['init_state_id'] in [7,8] for c in cases))
        first=execution['preflight_current_input'];self.assertEqual(sha(first['path']),first['sha256'])
        canonical=json.loads(Path(cases[0]['canonical_start_reference']).read_text())
        with np.load(first['path'],allow_pickle=False) as d:
            self.assertEqual(set(d.files),{'image','wrist_image','proprio','instruction'})
            observed=dict(image_sha256=ah(d['image']),wrist_sha256=ah(d['wrist_image']),proprio_sha256=ah(d['proprio']),instruction=str(d['instruction'].item()))
        self.assertEqual(observed,{k:canonical[k] for k in observed})
        self.assertFalse(execution['automatic_OOD_submission'])

    def test_actual_inherited_reset(self):
        rt=SimpleNamespace(mode='CPU_fixture',reference_cache={'stale':'entry'})
        policy=Policy(rt,'none');policy.calls=13;a=policy.reset();draw=np.random.standard_normal(4)
        rt.reference_cache['second']='stale';policy.calls=9;b=policy.reset()
        self.assertTrue(np.array_equal(draw,np.random.standard_normal(4)))
        self.assertEqual(policy.calls,0);self.assertFalse(rt.reference_cache)
        self.assertEqual(a['entries_cleared'],1);self.assertEqual(b['entries_cleared'],1)

    def test_actual_leases_keep_unresolved_failure(self):
        with tempfile.TemporaryDirectory(prefix='v110_budget_') as tmp:
            folder=Path(tmp);assets=folder/'assets';assets.mkdir();external=folder/'external';external.write_bytes(bytes(1000000));(assets/'link').symlink_to(external)
            self.assertLess(used_bytes(assets),100000)
            budget=Budget(folder/'ledger',assets,limit=1000000,per_case=100000,max_active=1)
            with budget.trial('one'):
                with self.assertRaises(AssertionError):budget.acquire('duplicate_writer')
            with self.assertRaisesRegex(RuntimeError,'interruption'):
                with budget.trial('failure'):raise RuntimeError('interruption')
            ledger=json.loads((budget.base/'budget.json').read_text())
            self.assertTrue(ledger['active']['failure']['unresolved_exception'])

    def test_real_old_success_and_failure_not_relabelled(self):
        old=ROOT/'alignment/v100_native_relation_evaluation'
        table=list(csv.DictReader((old/'full_results/rollouts.csv').open()))
        protocol=json.loads((ROOT/'alignment/v99_native_relation_main/evaluation_protocol.json').read_text())
        for success in [0,1]:
            row=next(r for r in table if r['suite']=='clean' and int(r['success'])==success)
            case=next(c for c in protocol['cases'] if c['case_id']==row['case_id'])
            model=dict(arm=row['arm'],sha256=row['checkpoint_sha256'])
            dest=Path(row['metadata']).parent
            actual=original_check(dest,case,model,protocol['identity_sha256'],require_v94_observer=False)
            self.assertEqual(actual['success'],success)
            with self.assertRaises((KeyError,AssertionError)):check_trial(dest,case,model,protocol['identity_sha256'])

    def test_selection_uses_clean_validation_not_OOD_or_resource_guard(self):
        p,proof=selection_fixture()
        for r in proof['results']:
            for cp in r['checkpoints']:cp['fake_OOD_success']=1 if cp['step']==20000 else 0
        self.assertEqual(selected_record(proof,p,'future')['step'],10000)

    def test_old_partial_or_nonfinite_model_metadata_refused(self):
        for filename in ['alignment/v99_native_relation_main/completed.json','alignment/v106_action_key_qualification/completed.json']:
            old=json.loads((ROOT/filename).read_text());p,_=selection_fixture()
            with self.assertRaises(AssertionError):selected_record(old,p,'none')
        p,proof=selection_fixture();proof['results']=proof['results'][:1]
        with self.assertRaises(AssertionError):selected_record(proof,p,'none')
        p,proof=selection_fixture();proof['results'][0]['validation_points'][1]['mean_action_loss']=float('nan')
        with self.assertRaises(AssertionError):selected_record(proof,p,'none')
        if not (TRAIN/'completed.json').exists():
            with self.assertRaises(FileNotFoundError):pinned_model('none')
        else:
            _,model=pinned_model('none');self.assertIn(model['step'],[5000,10000,15000,20000])

    def test_lost_timing_not_imputed_or_reason_to_rerun(self):
        self.assertIsNone(checked_seconds(dict(available=False,seconds=None,reason='valid_outcome_recovered_before_timing_commit'),65))
        self.assertEqual(checked_seconds(dict(available=True,seconds=[.1,.2]),2),[.1,.2])
        for bad in [dict(seconds=[0.]),dict(seconds=[float('nan')]),dict(seconds=[.1,.2])]:
            with self.assertRaises(AssertionError):checked_seconds(bad,1)


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES');execution,_=checked_plan()
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Contracts))
    assert result.wasSuccessful()
    assert not (BASE/'CPU_completed.json').exists()
    write(BASE/'CPU_completed.json',dict(status='completed_selected_key_evaluation_CPU_contracts',
        CPU_job=os.environ['SLURM_JOB_ID'],execution_plan_sha256=execution['identity_sha256'],
        tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),
        new_training_updates=0,new_rollouts=0,actual_GPU_deployment='not run',renderer='not run',IPC='not run',
        scope='CPU real protocol/old executed-artifact/reset/lease and synthetic selection/timing checks, not new GPU or control validation'))


if __name__=='__main__':main()
