"""Freeze three independent arms and admit only actual16-update qualification."""
import ast
from datetime import datetime,timezone

from .study_common import BASE,ROOT,ARMS,MODES,read,write,sha,digest,done,storage_room


def main():
    assert not (BASE/'qualification_admission.json').exists()
    primary=read(ROOT/'alignment/policy_reference_alignment/reports/LATEST.json')
    done(primary['cpu_job']);assert sha(primary['path'])==primary['sha256']
    completed=read(primary['path']);assert completed['new_rollouts']==280
    contrast=completed['anchored_alignment_contrasts']['OOD']
    assert contrast['cases']==120
    # Read the full locked result; this does not choose hyperparameters on it.
    cal=read(BASE/'CALIBRATION_COMPLETED.json');done(cal['job'])
    assert sha(cal['path'])==cal['sha256'];result=read(cal['path'])
    assert result['all_video_bridge_mean_gradients_nonzero'] and result['full_trainable_optimizer_RNG_unchanged']
    assert result['retained_policy_updates']==0
    dense=read(ROOT/'alignment/clean_dense_windows/plan.json')
    assert dense['unique_windows']==20000 and dense['validation_episodes_used']==0
    assert dense['identity_sha256']==digest({k:v for k,v in dense.items() if k!='identity_sha256'})
    checked_cal=read(BASE/'calibration_plan.json');source=read(ROOT/'alignment/policy_reference_alignment/training_plans/reference_control.json')
    assert source['initialization']==dense['common_initialization']==checked_cal['common_initialization']
    storage=read(BASE/'CPU_checkpoint_retention_sizing.json')
    assert storage['sizes']['full_optimizer']['raw_bytes']<100_000_000 and storage['sizes']['weights_only']['raw_bytes']<40_000_000
    files=[BASE/name for name in ('objective.py','training_core.py','study_common.py','qualification.py','prepare_qualification.py',
       'QUALIFY_GPU.sbatch','CPU_objective_verified.json','CPU_checkpoint_retention_sizing.json','calibration_plan.json','CALIBRATION_COMPLETED.json')]
    files += [ROOT/'alignment/clean_dense_windows/plan.json',ROOT/'alignment/clean_dense_windows/prepare.py',
              __import__('pathlib').Path(cal['path']),__import__('pathlib').Path(primary['path'])]
    for f in files:
        if f.suffix=='.py':ast.parse(f.read_text())
    sources=dict(source['sources']);sources.update({str(f.relative_to(ROOT)):sha(f) for f in files})
    plans={}
    (BASE/'qualification_plans').mkdir()
    for arm in ARMS:
        mode=MODES[arm];p=dict(utc=datetime.now(timezone.utc).isoformat(),arm=arm,mode=mode,
          initialization=source['initialization'],readout=checked_cal['readout'],
          schedule=dense['schedule'],data_plan=dense['identity_sha256'],
          validation_indices=source['validation_indices'],new_action_updates_planned=20000,
          qualification_retained_updates=16,reference_weight=1.,
          mean_weight=0. if mode=='none' else result['selected_global_mean_loss_weight'],
          mean_weight_calibration=cal,primary_completed=primary,
          primary_contrast_before_new_study=contrast,
          actor_architecture='Original native784 / original action DiT / same8160256 FP32 trainables; no inference teacher.',
          original_clean_LIBERO10_only=True,visual_or_latent_augmentation=False,action_innovation_weighting=False,
          checkpoint_retention='Permanent16/5k/10k weights-only; latest and final20k full optimizer/RNG. Only new internal rolling recovery lease can be atomically replaced; old files untouched.',
          validation_selection='Fixed final20k candidate; intermediate clean validation diagnostics only, no Plus checkpoint selection.',
          long_training_admitted=False,sources=sources)
        p['identity_sha256']=digest(p);write(BASE/'qualification_plans'/f'{arm}.json',p);plans[arm]=p['identity_sha256']
    with storage_room() as capacity:
        write(BASE/'qualification_admission.json',dict(status='completed_qualification_only_admission',plans=plans,capacity=capacity,
          actual_policy_updates=0,new_rollouts=0,qualification_must_pass_before_long_training=True,
          optimizer_equivalence_or_cold_restore_not_yet_run=True))
    print('THREE_ARM_MEAN_QUALIFICATION_ADMITTED',plans,flush=True)


if __name__=='__main__':main()
