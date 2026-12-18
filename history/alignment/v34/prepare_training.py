"""Lock one controlled clean-data trial after the read-only feasibility probe."""
import json
from .common import ASSETS, BASE, ROOT, digest, now, sha, storage_check, write


def main():
    assert not (BASE / 'training_plan.json').exists()
    probe_plan = json.loads((BASE / 'probe_plan.json').read_text())
    storage = storage_check(80_000_000_000)
    prior = json.loads((ROOT / 'alignment/v33/evaluation_models.json').read_text())['models']
    old_protocol = ROOT / 'alignment/v33/experiment_plan.json'
    cases = json.loads(old_protocol.read_text())['evaluation']['cases']
    assert len(cases) == 140 and sum(case['suite'] == 'clean' for case in cases) == 20
    sources = {}
    for directory in ['alignment/v34', 'alignment/v6', 'alignment/v7', 'alignment/v10',
                      'alignment/v3', 'alignment/src', 'alignment/wrappers']:
        for path in (ROOT / directory).glob('*.py'):
            sources[str(path.relative_to(ROOT))] = sha(path)
    for name in ['alignment/v33/evaluate.py', 'alignment/v33/train.py', 'alignment/v33/train_revision1.py',
                 'alignment/v33/losses.py', 'alignment/v33/cross_view_soft.py', 'alignment/v33/temporal.py',
                 'alignment/v34/run.sbatch', 'dataset_split_v3.json',
                 'phase1/scripts/run_diagnostic.py', 'alignment/scripts/evaluate_plus.py']:
        sources[name] = sha(ROOT / name)
    plan = dict(created_utc=now(), probe_plan_sha256=probe_plan['identity_sha256'],
        weighted_admission='completed prelocked probe must pass numerical feasibility before this arm starts',
        hypothesis='Test training adequacy of the three v33 objectives and action-sensitive spatial weighting of frozen Theia supervision',
        training=dict(arms=['baseline', 'patch', 'relation', 'cross_view', 'temporal_stage', 'weighted'],
            seed=0, total_updates=20000, segment_endpoints=[5000, 10000, 15000, 20000],
            dataset='clean LIBERO-10 only', train_episodes=308, validation_episodes=71,
            batch_size=1, gradient_accumulation=1, learning_rate=1e-5,
            optimizer='existing AdamW betas(.9,.95), decay1e-8, clip1',
            patch_weight=.1, uniform_fraction=.5,
            initialization='same released C0 with libero_all prior',
            existing_arms='strictly resume their existing clean-only 2000-step parameter/optimizer/RNG states',
            weighted='independent C0, no control parameters inherited',
            windows='existing v6 sampler indexed by absolute update, continues varying beyond 2000',
            validation='all 71 episodes x fixed 25%/75% windows = 142, uniform action and patch metrics',
            endpoint_selection='prelocked 20000, validation does not choose endpoint', augmentation=None,
            resource_rule='no GPU-hour budget; obey actual Slurm limits and 400GB shared storage cap'),
        historical_checkpoints={arm: prior[arm] for arm in ['baseline', 'patch', 'relation', 'cross_view', 'temporal_stage']},
        historical_training_logs={
            'baseline': str(ROOT / 'alignment/v7/outputs/full_data2000_attempt0/warm_baseline/seed0/updates.jsonl'),
            'patch': str(ROOT / 'alignment/v10/outputs/H17_full2000_attempt0/warm_theia/seed0/updates.jsonl'),
            **{arm: str(ROOT / 'alignment/v33/outputs' / f'{arm}_full_attempt{1 if arm == "cross_view" else 0}' / 'warm_theia/seed0/updates.jsonl')
               for arm in ['relation', 'cross_view', 'temporal_stage']}},
        evaluation=dict(cases=cases, cases_per_model=140, total_rollouts=840,
            role='previously exposed development LIBERO10/Plus visual subset',
            old_protocol_sha256=sha(old_protocol), policy_seed=7, reset_every_trial=True,
            pairing='same raw physical state, warmup state, RGB/proprio/instruction and RNG rules',
            step_limit=520, replanning=8, model_endpoint_selected_from_ood_results=False,
            exposure='The v33 cases are already exposed and serve as development comparisons. No unseen-final claim.'),
        storage=storage, assets=str(ASSETS), sources=sources)
    plan['identity_sha256'] = digest(plan)
    write(BASE / 'training_plan.json', plan)
    print(json.dumps(dict(plan_sha256=plan['identity_sha256'], storage=storage)))


if __name__ == '__main__':
    main()
