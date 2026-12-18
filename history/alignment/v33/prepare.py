"""Freeze clean-only methods and the already reserved evaluation case list."""
import json
from pathlib import Path
from .common import ASSETS, BASE, ROOT, METHODS, digest, now, sha, storage_check, write


def main():
    ASSETS.mkdir(parents=True, exist_ok=True)
    assert not (BASE / 'experiment_plan.json').exists()
    storage = storage_check(20_000_000_000)
    heldout = json.loads((ROOT / 'alignment/v8/evidence/heldout_protocol.json').read_text())
    assert heldout['identity_sha256'] == '5f75a69ae1507c03add28307b322123534300bbed696cb0ddb013f45bd234b4f'
    assert len(heldout['cases']) == 140
    sources = {}
    for directory in ['alignment/v33', 'alignment/v6', 'alignment/v7', 'alignment/v10',
                      'alignment/v3', 'alignment/src', 'alignment/wrappers']:
        for path in (ROOT / directory).glob('*.py'):
            sources[str(path.relative_to(ROOT))] = sha(path)
    for name in ['phase1/scripts/run_diagnostic.py', 'alignment/scripts/evaluate_plus.py',
                 'alignment/v33/run.sbatch', 'alignment/configs/C0.json', 'dataset_split_v3.json',
                 'alignment/v8/evidence/heldout_protocol.json']:
        sources[name] = sha(ROOT / name)
    plan = dict(status='locked_before_training_and_new_evaluation', created_utc=now(),
        training=dict(dataset='LIBERO-10 only', train_episodes=308, validation_episodes=71,
                      action_updates=2000, seed=0, action_batch=1, gradient_accumulation=1,
                      main_objectives='existing action FM + valid video FM + 0.1 Theia-H17 patch cosine',
                      augmentation=None, learning_rate=1e-5, optimizer='AdamW betas(.9,.95) decay1e-8 clip1',
                      initialization='independent same released C0; prior libero_all',
                      trainable='existing video/action rank8 LoRA, eight readers, Theia loss projector',
                      validation_steps=[0, 500, 1000, 1500, 2000], checkpoint_selection='fixed 2000'),
        methods=dict(
            relation='Theia within-camera current patch cosine-relation matrices on all eight actual actor memories',
            cross_view='Theia mutual-nearest cross-camera current patches, cosine>=.7 and margin>=.02; symmetric InfoNCE temperature.1 on actual memories',
            temporal_stage='Theia16-anchor cross-demonstration monotonic DTW with .2 standardized recorded-proprio cost; stage soft-CE temperature.1, Gaussian target width.75 on projected actor-memory means'),
        calibration=dict(windows='first20 train windows', auxiliary_to_action_memory_gradient_ratio=.05,
                         statistic='median per-window ratio', no_outcomes_used=True),
        temporal_adaptation='Fixed-teacher DTW stage distillation with train-only centering and scale. This is an adaptation inspired by temporal video alignment, not a reproduction of TCC.',
        teacher_input='clean recorded training RGB. Validation teacher frames stay in validation.',
        evaluation=dict(cases=heldout['cases'], original_protocol_sha256=heldout['identity_sha256'],
                        cases_per_model=140, clean=20, OOD=120, models=5, training_seeds=1,
                        categories=['Light Conditions', 'Background Textures', 'Sensor Noise'],
                        total_new_rollouts=700, scope='LIBERO-10/Long visual subset',
                        limitations=heldout['limitations'], fixed_policy_rng=7,
                        independent_of_training_demos='raw-start overlap with training demonstrations not established',
                        no_outcome_based_selection=True),
        storage=dict(cap_bytes=400_000_000_000, initial=storage,
                     expected_increment_upper_estimate_bytes=20_000_000_000,
                     checkpoints_and_assets=str(ASSETS), code_and_logs=str(BASE)),
        sources=sources)
    plan['identity_sha256'] = digest(plan)
    write(BASE / 'experiment_plan.json', plan)
    models = {}
    for arm, name in [('baseline', 'alignment/v7/outputs/full_data2000_attempt0/warm_baseline/seed0/step_02000_control_locked.pt'),
                      ('patch', 'alignment/v10/outputs/H17_full2000_attempt0/warm_theia/seed0/step_02000_locked.pt')]:
        path = ROOT / name
        models[arm] = dict(checkpoint=str(path), sha256=sha(path), step=2000, training_source='reused existing clean-only experiment')
    write(BASE / 'evaluation_models.json', dict(plan_sha256=plan['identity_sha256'], models=models))
    write(BASE / 'STATUS.json', dict(status='preparation_completed', bank_job=6971796,
                                    training={method:'planned' for method in METHODS}, evaluation='planned', new_rollouts=0))
    print(json.dumps(dict(identity=plan['identity_sha256'], storage=storage, models=list(models))))


if __name__ == '__main__':
    main()
