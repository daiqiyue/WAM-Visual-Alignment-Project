"""Lock matching budget/validation/storage/Slurm after real16 qualification."""
import json
import os
import subprocess
import unittest
from collections import Counter
from pathlib import Path
from v33.common import ROOT, digest, sha, write, now
from v34 import safe_storage
from v6.data import Windows
from .helpers import select_checkpoint, seconds
from .common import BASE, assert_training_allowed
from .test_accounting import AccountingContracts


class Contracts(unittest.TestCase):
    def test_clean_selection_and_resource_checkpoint_exclusion(self):
        records = [dict(step=s, role='milestone') for s in [5000, 10000, 15000, 20000]]
        records.append(dict(step=12345, role='resource_resume_only'))
        vals = [dict(step=s, scope='full', mean_action_loss=x) for s, x in [(5000,.1),(10000,.08),(15000,.08),(20000,.09)]]
        self.assertEqual(select_checkpoint(records, vals)['step'], 10000)
        for row in records:
            row['fake_OOD_success'] = 1. if row['step'] == 20000 else 0.
        self.assertEqual(select_checkpoint(records, vals)['step'], 10000)

    def test_walltime_parser(self):
        self.assertEqual(seconds('10:00:00'),36000)
        self.assertEqual(seconds('1-00:00:00'),86400)
        self.assertEqual(seconds('00:59:17'),3557)


def main():
    assert_training_allowed()
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    assert not (BASE / 'plan.json').exists()
    qp = ROOT / 'alignment/v106_action_key_qualification/plan.json'
    qf = ROOT / 'alignment/v106_action_key_qualification/completed.json'
    q = json.loads(qf.read_text());old = json.loads(qp.read_text())
    assert q['status'] == 'completed_all3_action_key16_GPU_CPU_verified'
    assert q['common_initialization_exact'] and q['retained_updates'] == 48 and q['actual_step_calls'] == 54
    assert all(r['optimizer_RNG_parameters_next_update_exact'] and r['teacher_removed_actions_exact'] for r in q['results'])
    sources = old['sources'].copy()
    for path in [qp, qf, ROOT / 'dataset_split_v3.json']:
        sources[str(path.relative_to(ROOT))] = sha(path)
    for path in BASE.iterdir():
        if path.suffix in ['.py','.sbatch']:
            sources[str(path.relative_to(ROOT))] = sha(path)
    for name, expected in sources.items():
        assert sha(ROOT / name) == expected, name
    suite=unittest.TestSuite([unittest.defaultTestLoader.loadTestsFromTestCase(klass)
                             for klass in (Contracts,AccountingContracts)])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    assert result.wasSuccessful()
    train, val = Windows('train'), Windows('validation')
    assert len(train.episodes)==308 and len(val.episodes)==71
    assert not {e['episode_index'] for e in train.episodes} & {e['episode_index'] for e in val.episodes}
    specs = [train.spec(i) for i in range(20000)]
    assert Counter(s['task_index'] for s in specs)=={i:2000 for i in range(10)}
    coverage = dict(episodes=len({s['episode_index'] for s in specs}),
                    windows=len({(s['episode_index'],s['frame']) for s in specs}), role='Sampler forecast, not completed training')
    assert coverage['episodes']==308
    partition = subprocess.run(['scontrol','show','partition','coe-gpu'],capture_output=True,text=True,check=True).stdout
    qos = subprocess.run(['sacctmgr','-nP','show','qos','coe-ice','format=Name,MaxTRESRunMinsPerUser'],capture_output=True,text=True,check=True).stdout
    assert 'MaxTime=16:00:00' in partition and 'gres/gpu=1920' in qos
    # Four milestones and at most one time-guard checkpoint per arm.
    # 105MB exceeds the qualified98.4MB raw state, including20k coverage growth.
    checkpoint_bound = 105_000_000
    checkpoint_total = 15 * checkpoint_bound
    log_bound = 128_000_000
    evaluation_reserve = 1_800_000_000
    reserve = checkpoint_total + log_bound + evaluation_reserve
    safe_storage.BASE = BASE
    capacity = safe_storage.storage_check(reserve)
    value = dict(utc=now(), version='v107_matched_actual_key20000_clean_only', sources=sources,
        arms=old['arms'], seed=0, updates=20000, bootstrap_step=16,
        qualification_plan=str(qp.relative_to(ROOT)), qualification_completed=str(qf.relative_to(ROOT)),
        qualification_prefix_inside_total_budget=True, new_retained_updates_per_arm=19984,
        main_cold_restore_probe_step_calls_per_arm=2,
        alignment_weight=old['alignment_weight'], same_optimizer_and_update_implementation=True,
        teacher_cost='Per-allocation monotone counters separated into validation, coldrestore probes and retained updates; sum all allocations after resource resume. Original16qualification+2probes kept separate with unavailable historical timer split, never estimated.',
        common_initial_trainables_sha256=old['expected_initial_trainables_sha256'],
        full_validation_indices=list(range(142)),
        short_validation_indices=[x['index'] for x in json.loads((ROOT/'alignment/v97_temporal_correspondence/plan.json').read_text())['samples']['validation']],
        full_validation_steps=[2500,5000,10000,15000,20000],
        short_validation_steps=[i for i in range(1000,20001,1000) if i not in [5000,10000,15000,20000]],
        save_steps=[5000,10000,15000,20000], maximum_validation_degradation_ratio=2.,
        checkpoint_selection='Among the4milestones, minimum full142clean validation actionFM; equalvalue picks earlierstep. Same ruleallarms; no OOD/control outcomes or differentteacher ownloss in selection.',
        checkpoint='All4milestones fullFP32AdamW/RNG; optionalone full resource-resume checkpoint perarm, never evaluation candidate. Existing files never overwritten.',
        maximum_one_checkpoint_bytes=checkpoint_bound, checkpoint_storage_bound=checkpoint_total,
        maximum_main_log_and_snapshot_bytes=log_bound, future_evaluation_reservation_bytes=evaluation_reserve,
        future_eval_scope='Reserve only; no eval submission. Same original20clean+120OOD cases intended for development after clean/source review; exposed not final/fullPlus. New eval needs actualcapacity and explicit artifact budget/concurrency lock.',
        all_new_reservation_bytes=reserve, capacity=capacity, planned_coverage=coverage,
        data='Only existing308cleanLIBERO10train episodes and71disjointvalidation, balanced task/stage varyingwindow sampler; no Plus images/operators/augmentation/innovationW.',
        interface='Originalnative784current+future-noise, originalDiT/QVLoRA/videoLoRA/8residualbridges; no new actor head/query or online teacher',
        objective='None/current/future differ only visual relation target, mean over8actualfrozenkeyoutputs. ActionFM andvideoFM retained; same lambda/LR/frozenrange/maxbudget.',
        bootstrap='FreshC0 construction checked then strict coldload eachown16prefix inclFP32AdamW/RNG; step17twice rollback16exact; no othermethodweights and no additional16 in20000.',
        resource='ece/coe-gpu/coe-ice,H100x1/8CPU/96G,platinum8462y+,10h each,3concurrent=1800requestedGPUminutes<=1920; no totalGPUhour cap.',
        resource_walltime_guard_seconds=900, maximum_guard_checkpoints_per_arm=1,
        resource_resume='Explicit receipt only after authoritative oldGPUterminal audit; never restart due observationtimeout. Timeguard yields fullstate and doesnot mark20000 complete.',
        previous_results_preserved=True, old32_extended=False, evaluation_submitted=False,
        interpretation='Budget is trial maximum not convergence/robustness promise. Independent clean validation selects checkpoints; do not reuse exposed v3final as unseen test.')
    value['identity_sha256']=digest(value)
    write(BASE/'plan.json',value)
    write(BASE/'CPU_completed.json',dict(status='admitted_matched_action_key20000_after_actual16',CPU_job=os.environ['SLURM_JOB_ID'],utc=now(),
          plan_sha256=value['identity_sha256'],capacity=capacity,CPU_contract_tests=result.testsRun,planned_coverage=coverage,
          GPU_main_submitted=False,new_policy_updates=0))
    write(BASE/'resource_permissions.json',dict(partition=partition,qos=qos,requested_GPU_minutes=1800,observed_max_GPU_minutes=1920))
    print('ADMITTED_MATCHED_KEY20000',value['identity_sha256'],flush=True)


if __name__=='__main__':main()
