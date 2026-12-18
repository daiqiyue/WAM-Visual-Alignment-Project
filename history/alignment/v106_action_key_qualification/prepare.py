"""Admit only matched16-update runs after actual full old evaluation review."""
import json
import os
from pathlib import Path
from v33.common import ROOT, digest, now, sha, write
from v34 import safe_storage

BASE = Path(__file__).parent


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    assert not (BASE / 'plan.json').exists()
    parent = ROOT / 'alignment/v105_action_key_zero_update'
    proof = json.loads((parent / 'completed.json').read_text())
    assert proof['status'] == 'completed_wholeC0_zero_update_GPU_and_CPU_verified'
    assert sha(proof['result']) == proof['result_sha256']
    zero = json.loads(Path(proof['result']).read_text())
    assert zero['optimizer_updates'] == zero['new_rollouts'] == 0
    assert zero['trainables_unchanged'] and len(zero['actual_key_gradients']) == 20
    original = json.loads((parent / 'plan.json').read_text())
    completed = ROOT / 'alignment/v100_native_relation_evaluation/full_completed.json'
    table_ref = json.loads(completed.read_text())
    assert sha(table_ref['summary']) == table_ref['sha256']
    table = json.loads(Path(table_ref['summary']).read_text())
    assert table['status'] == 'completed_full_native_relation5000_development_CPU_verified'
    assert table['valid_rollouts'] == 420
    sources = original['sources'].copy()
    for path in BASE.iterdir():
        if path.suffix in ['.py', '.sbatch']:
            sources[str(path.relative_to(ROOT))] = sha(path)
    for name, expected in sources.items():
        assert sha(ROOT / name) == expected, name
    safe_storage.BASE = BASE
    capacity = safe_storage.storage_check(900_000_000)
    value = dict(utc=now(), sources=sources, arms=['none', 'current', 'future'], seed=0,
        updates=16, next_update_restore_probes=2,
        expected_initial_trainables_sha256=zero['common_initial_trainables_sha256'],
        alignment_weight=original['diagnostic_weight_only'],
        weight_selection='Adopt only for qualification the prior20cleantrain H17feature5% diagnostic. Zero-update fullC0 group check found medianweightedaux1.65% of action+video gradient, no extra clip. Not selected from OOD outcomes or a5% allparameter guarantee.',
        objective='All8 actual frozen actionto_k outputs, teacher current_current/current_near spatial relations, symmetricKL temperature0.1. No replay in trainingloss.',
        optimizer='Existing336FP32 trainabletensors, AdamWlr1e-5 beta(.9,.95),wd1e-8,clip1,batch1,4FMrepeats; actionFM and videoFM retained',
        input='Native784current+future-noise, originalDiT/QVLoRA/videoLoRA/8bridges. No new head/query/predictor/projector or online teacher.',
        common_initialization='Each independently freshC0 seed0; no advanced oldmodel or othermethod parameters inherited',
        data='OnlycleanLIBERO10, existing308train/71validation episode split; no Plus images/operators/augmentation/innovationW',
        control='Samearchitecture/frozenrange/weight/optimizer/budget. none noaux; current studentT0_T1 vs teacherT0_T0; future vs teacherT0_Tnear.',
        qualification='16actualupdates, savefullFP32AdamW/RNG,17thupdate twicewithactualrestore and rollback16; teacherremovedphysicalactions exact; independentCPU sources/checkpoints/coverage/commoninit',
        prior_full_evaluation=str(completed), prior_full_evaluation_summary_sha256=table_ref['sha256'],
        prior_evaluation_review='AI read all full420 rates, pairedchanges/taskintervals and sourceaudit, not humanvideo review. Nativeclean restored; rawfuture OOD67/120 versus none65/current68 not a reliable general gain.',
        new_mechanism_basis='WholeC0 actualkeys/readout/gradient and parameterrestore passed; move supervision to representations directly read by actor instead of blindly extending failed32 or rawH17.',
        reserved_new_bytes=900_000_000, maximum_one_checkpoint_bytes=250_000_000, capacity=capacity,
        retained_updates_all3=48, actual_step_calls_all3=54, new_rollouts=0,
        nonzero_qualification_admitted=True, main_training_admitted=False,
        conditional_next_main_budget_target=20000,
        main_budget_scope='Prospective matchedsingle-seed budget after actual16qualification/restore/throughput and freshcapacity pass; no mainjob submitted or convergence promise.',
        limits='Qualification only. Do not continue failed32 or automatically launch longtraining/evaluation; inspect actualproof first.')
    value['identity_sha256'] = digest(value)
    write(BASE / 'plan.json', value)
    write(BASE / 'prepare_completed.json', dict(status='admitted_three16_action_key_qualifications_only',
        CPU_job=os.environ['SLURM_JOB_ID'], utc=now(), plan_sha256=value['identity_sha256'], capacity=capacity))
    print('ADMITTED_NEW_KEY16_ONLY', value['identity_sha256'], flush=True)


if __name__ == '__main__':
    main()
