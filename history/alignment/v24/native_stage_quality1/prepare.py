"""Freeze all settings, both stages and metrics before any native predictions."""
import csv
import datetime
from pathlib import Path
from .common import HERE, ROOT, SETTINGS, DOMAINS, training_gate, read, sha, digest, write_new


def main():
    training, _ = training_gate()
    storage = read(ROOT / 'alignment/v6/storage.json')
    assets = Path(storage['assets_root']) / 'diagnostics/v24_native_stage_quality1'
    assets.mkdir(parents=True, exist_ok=False)
    for name in ['evidence', 'outputs', 'jobs']:
        (assets/name).mkdir()
        (HERE/name).symlink_to(assets/name)
    summary = read(ROOT/'alignment/v24/evaluation/summary.json')
    assert summary['new_valid_trials'] == 40 and not summary['replication_priority']
    from v21.training_common import completed
    completed(summary['CPU_job'])
    results = list(csv.DictReader((ROOT/'alignment/v24/evaluation/by_case.csv').open()))
    admission = read(ROOT/'alignment/v24/full_admission.json')
    models = []
    for setting, mode in [('background_aug','native_official_aug'),('uniform_memory','native_official_memory'),('velocity_memory','native_official_memory')]:
        expected = {r['checkpoint_sha256'] for r in results if r['setting'] == setting}
        assert len(expected) == 1
        checkpoint = (ROOT/f'alignment/v21/outputs/optical_background5000_attempt0/{mode}/seed0/step_05000_locked.pt'
                      if setting != 'velocity_memory' else Path(admission['models'][0]['checkpoint']))
        assert sha(checkpoint) == next(iter(expected))
        validation = checkpoint.parent/'validation_05000.json'
        assert validation.is_file()
        models.append(dict(setting=setting, mode=mode, checkpoint=str(checkpoint), sha256=sha(checkpoint),
                           validation=str(validation), validation_sha256=sha(validation)))
    split = read(ROOT/'dataset_split_v3.json')
    episodes = sorted([e for e in split['episodes'] if e['split']=='validation' and e['length']>=9],
                      key=lambda e:(e['task_index'],e['episode_index']))
    train_ids = {e['episode_index'] for e in split['episodes'] if e['split']=='train' and e['length']>=9}
    windows = []
    for task in range(10):
        first = next(i for i,e in enumerate(episodes) if e['task_index']==task)
        ep = episodes[first]
        for phase, fraction in enumerate([.25,.75]):
            frame = int((ep['length']-1)*fraction)
            windows.append(dict(validation_index=2*first+phase, task_index=task,
                episode_index=ep['episode_index'], frame=frame, episode_length=ep['length'],
                phase=['early25','late75'][phase], requested_fraction=fraction,
                key=f"episode{ep['episode_index']}:frame{frame}", video_seed=900+2*first+phase,
                action_seed=901+2*first+phase))
    assert len(windows)==20 and len({w['episode_index'] for w in windows})==10
    assert train_ids.isdisjoint({w['episode_index'] for w in windows})
    for model in models:
        assert [r['sample'] for r in read(model['validation'])['samples']] == [w['key'] for w in windows]
    names=['common.py','prepare.py','preflight.py','observe.py','run.py','admit.py',
           'preflight.sbatch','run.sbatch','admit.sbatch']
    sources={str((HERE/n).resolve()):sha(HERE/n) for n in names}
    for p in [ROOT/'dataset_split_v3.json',ROOT/'alignment/v24/evaluation/summary.json',
              ROOT/'alignment/v24/evaluation/by_case.csv',ROOT/'alignment/v24/full_admission.json',
              ROOT/'alignment/v14/paired_data/plan.json',ROOT/'alignment/v14/paired_data/render_audit.json',
              ROOT/'alignment/v14/paired_data/label_verification.json',ROOT/'alignment/v16/cache_admission.json',
              ROOT/'alignment/v14/data.py',ROOT/'alignment/v16/data.py',ROOT/'alignment/v21/data.py',
              ROOT/'alignment/v8/augmentation.py',ROOT/'alignment/v6/runtime.py',ROOT/'alignment/v7/runtime.py',
              ROOT/'alignment/v21/evaluation/evaluator.py',ROOT/'alignment/v24/evaluation/evaluator.py',
              ROOT/'phase1/scripts/run_diagnostic.py',ROOT/'alignment/scripts/evaluate_plus.py']:
        sources[str(p.resolve())]=sha(p)
    stats = ROOT/'phase1/assets/mondo-robotics/dit4dit-model/dit4dit_libero/dataset_statistics.json'
    sources[str(stats.resolve())]=sha(stats)
    for model in models:sources[str(Path(model['validation']).resolve())]=model['validation_sha256']
    plan=dict(created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(), state='planned',
        training_plan_sha256=training['identity_sha256'], models=models, windows=windows, domains=DOMAINS,
        sources=sources, stats_path=str(stats), predictions=240, reference_parity_calls=3,
        initialization='Read-only exact locked5000 endpoints; no optimizer or new policy training',
        selection='Same first validation episode per task, floor((length-1)*0.25/0.75), all20 windows; no outcome filtering',
        input='Only current two RGB views, current proprio/instruction; future slots remain original Gaussian noise',
        label_flow='Demonstration action targets saved separately; integrity hashes may be checked, but action values are decoded only by the CPU metric reader after GPU predictions',
        primary_metrics=['masked normalized native sampled first6 action MSE to demonstration',
                         'masked normalized native sampled7D MSE to demonstration',
                         'executed continuous6D command MSE to decoded demonstration',
                         'executed gripper accuracy', 'same-noise own-clean native sampled7D difference',
                         'same-noise own-clean executed7D difference'],
        reporting='All3 settings x4 domains x2 stages,10 windows per stage; all240 rows retained; no significance or success-rate inference',
        limitation='One generated sample per window. A demonstration is one possible action sequence, not the unique correct control. Teacher-forced states are not a closed-loop trajectory; validation has already been reused in development.',
        figures=['normalized6D_quality_4domains','native7D_invariance_3domains','gripper_accuracy_4domains'],
        new_rollouts=0, optimizer_updates=0, new_teacher=False, goal_achieved=False)
    plan['identity_sha256']=digest(plan)
    write_new(HERE/'evidence/plan.json',plan)
    print(plan['identity_sha256'])


if __name__=='__main__':main()
