"""After actual smoke termination, validate artifacts/cost before one pilot."""
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess

BASE=Path(__file__).resolve().parents[1]
ROOT=BASE.parents[1]


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,value):
    temp=path.with_suffix('.partial')
    temp.write_text(json.dumps(value,indent=2)+'\n')
    temp.replace(path)


def reject(reason,**details):
    write(BASE/'evidence/pilot_admission.json',dict(status='not_admitted',reason=reason,**details))
    print(json.dumps(dict(status='not_admitted',reason=reason)))


def main():
    target=BASE/'evidence/pilot2000_plan.json'
    if target.exists():
        print('Existing selected pilot protocol: inspect scheduler/comment; no automatic duplicate submission')
        return
    plan=read(BASE/'evidence/smoke_plan.json')
    jobs=read(BASE/'evidence/jobs.json')
    job=jobs['GPU_smoke_job'];assert job.isdigit()
    raw=subprocess.run(['scontrol','show','job','-o',job],check=True,capture_output=True,text=True,timeout=20).stdout
    fields=dict(p.split('=',1) for p in raw.split() if '=' in p)
    if fields['JobState'] not in ['COMPLETED','TIMEOUT'] or fields['Restarts']!='0':
        reject('smoke_scheduler_state_requires_inspection',scheduler=fields)
        return
    raw_account=subprocess.run(['sacct','-j',job,'--format=JobIDRaw,State,ElapsedRaw,ExitCode','-n','-P'],
                               check=True,capture_output=True,text=True,timeout=20).stdout
    primary=next(line.split('|') for line in raw_account.splitlines() if line.startswith(job+'|'))
    spent=int(primary[2])
    write(BASE/'evidence/smoke_accounting.json',dict(job_id=job,state=primary[1],GPU_seconds=spent,
          exit_code=primary[3],raw_sacct=raw_account,terminal_TIMEOUT_not_relabelled=primary[1]=='TIMEOUT'))
    for name,h in plan['sources'].items():assert sha(ROOT/name)==h,name
    for mode in plan['modes']:
        out=BASE/'outputs'/plan['labels']['smoke']/mode/'seed0'
        status=read(out/'status.json') if (out/'status.json').exists() else None
        if not (status and status['status']=='completed' and status['updates_completed']==16
                and status['resume_test']['passed'] and status['inference_test']['exact_repeat']):
            reject('smoke_component_not_completed',mode=mode,status=status,actual_smoke_GPU_seconds=spent)
            return
    import torch
    import numpy as np
    torch.set_num_threads(1)
    assert not torch.cuda.is_initialized()
    split=read(ROOT/'dataset_split_v3.json')
    c0=read(ROOT/'alignment/configs/C0.json')['identity_sha256']
    storage=read(ROOT/'alignment/v6/storage.json')
    assert sha(ROOT/'dataset_split_v3.json')==plan['dataset_split_sha256']
    eligible={e['episode_index'] for e in split['episodes'] if e['split']=='train' and e['length']>=9}
    validation={e['episode_index'] for e in split['episodes'] if e['split']=='validation'}
    medians=[];audits=[];initial=[];samples=[];augmentations=[]
    for mode in plan['modes']:
        out=BASE/'outputs'/plan['labels']['smoke']/mode/'seed0'
        status=read(out/'status.json');init=read(out/'initialization.json')
        assert init['C0']==c0
        protocol=read(out/'protocol.json')
        assert protocol['effective_alignment_weight']==(0. if mode=='augmentation_only' else .1)
        assert read(out/'initial_parity.json')['passed']
        assert status['resume_test']['parameter_max_abs_difference']==0
        assert status['inference_test']['shape']==[8,7]
        assert status['inference_test']['routing']==list(range(8))*4
        assert read(out/'restore_loss_checks.json')['same_augmentation_and_all_losses']
        probe=read(out/'optical_gradient_checks.json')
        assert probe['status']=='passed_all5_optical_gradient_probes' and probe['trained_updates']==0
        assert probe['parameter_sha256_before']==probe['parameter_sha256_after']
        assert probe['GPU_RNG_restored'] and probe['module_modes_restored']
        assert len(probe['results'])==5
        for r in probe['results']:
            assert r['future_initial_noise_exact'] and r['clean_target_detached'] and r['no_true_future_in_condition']
            assert r['auxiliary_gradient_video_LoRA_norm_unweighted']>0 and r['auxiliary_gradient_bridge_norm_unweighted']>0
            assert r['auxiliary_gradient_native_action_parameter'] is None
        rows=[json.loads(line) for line in (out/'updates.jsonl').read_text().splitlines()]
        assert [r['step'] for r in rows]==list(range(1,17))
        assert all(r['alignment_weight']==(0. if mode=='augmentation_only' else .1) for r in rows)
        assert all(not r['augmentation']['uses_future'] and not r['augmentation']['diagnostic_override'] for r in rows)
        assert all(math.isfinite(r[k]) for r in rows for k in ['action_loss','alignment_loss','grad_norm'])
        samples.append([r['sample'] for r in rows]);augmentations.append([r['augmentation'] for r in rows])
        for name,h in plan['sources'].items():assert sha(out/'source_snapshot_complete'/name)==h,name
        ckpt=out/'step_00016_locked.pt'
        payload=torch.load(ckpt,map_location='cpu',weights_only=False)
        assert ckpt.resolve().is_relative_to(Path(storage['checkpoints_root']))
        assert payload['step']==16 and payload['initialization']==init
        assert all(torch.isfinite(x).all() for x in payload['parameters'].values())
        assert all(torch.isfinite(x).all() for s in payload['optimizer']['state'].values()
                   for x in s.values() if isinstance(x,torch.Tensor))
        assert set(payload['coverage']['windows'])==set(samples[-1])
        assert set(payload['coverage']['episodes'])<=eligible
        assert not(set(payload['coverage']['episodes']) & validation)
        action_path=out/'smoke_actions.npy'
        assert action_path.is_symlink() and action_path.resolve().is_relative_to(Path(storage['assets_root']))
        actions=np.load(action_path)
        assert actions.shape==(8,7) and np.isfinite(actions).all()
        first=read(out/'validation_00000.json');last=read(out/'validation_00016.json')
        if last['mean_action_loss']>=2*first['mean_action_loss']:
            reject('coarse_clean_validation_instability_not_a_control_metric',mode=mode)
            return
        med=statistics.median(r['seconds'] for r in rows[4:])
        medians.append(med);initial.append(init['initial_action_and_bridge_sha256'])
        audits.append(dict(mode=mode,checkpoint=str(ckpt),checkpoint_sha256=sha(ckpt),
            shared_checkpoint=str(ckpt.resolve()),median_cached_update_seconds=med,
            distinct_smoke_windows=len(set(samples[-1])),coverage=payload['coverage'],
            parameters_finite=True,optimizer_finite=True,all_losses_exact_restore=True,
            native_C0_parity_and_sampling=True,all5_optical_gradient_probes=probe['results']))
        del payload
    assert samples[0]==samples[1] and augmentations[0]==augmentations[1] and len(set(initial))==1
    assert not torch.cuda.is_initialized()
    estimate=2000*sum(medians)*1.2+1000
    if estimate>plan['GPU_caps_seconds']['training']:
        reject('measured_training_estimate_exceeds_proposed_cap',estimated_GPU_seconds=estimate,
               actual_smoke_GPU_seconds=spent,median_update_seconds=medians,audits=audits)
        return
    if spent+plan['GPU_caps_seconds']['training']+plan['GPU_caps_seconds']['evaluation']>18000:
        reject('remaining_cohort_budget_insufficient',actual_smoke_GPU_seconds=spent)
        return
    full=copy.deepcopy(plan)
    full['parent_smoke_plan_sha256']=plan['identity_sha256']
    full['GPU_caps_seconds']['smoke']=spent
    extras=[Path(__file__),BASE/'orchestration/__init__.py',BASE/'orchestration/prepare_pilot.sbatch',BASE/'pilot.sbatch']
    full['sources'].update({str(p.relative_to(ROOT)):sha(p) for p in extras})
    proof=dict(status='passed_actual_smoke_and_cost',actual_smoke_GPU_seconds=spent,
        smoke_job_id=job,smoke_Slurm_terminal_state=primary[1],source_sha256=full['sources'],
        estimated_training_GPU_seconds=estimate,estimate_rule='2000*sum medians after4 warmup updates*1.2+1000 setup/validation reserve',
        common_initial_head_sha256=initial[0],sampling_and_augmentation_exactly_paired=True,
        no_smoke_weight_inheritance=True,audits=audits,CPU_gate_does_not_compute_GPU=True)
    write(BASE/'evidence/pilot_admission.json',proof)
    full['proof_sha256']['pilot_admission.json']=sha(BASE/'evidence/pilot_admission.json')
    full.pop('identity_sha256')
    full['identity_sha256']=hashlib.sha256(json.dumps(full,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    write(target,full)
    response=subprocess.run(['sbatch','--parsable','--comment='+full['identity_sha256'],str(BASE/'pilot.sbatch')],
                            cwd=ROOT,check=True,capture_output=True,text=True,timeout=30)
    pilot_job=response.stdout.strip().split(';')[0];assert pilot_job.isdigit()
    jobs.update(full_training_job=pilot_job,full_training_state='submitted_not_completed',
                pilot_plan_sha256=full['identity_sha256'],actual_smoke_GPU_seconds=spent)
    write(BASE/'evidence/jobs.json',jobs)
    print(json.dumps(dict(status='pilot_submitted_not_completed',job_id=pilot_job,
                         estimated_GPU_seconds=estimate,actual_smoke_GPU_seconds=spent)))


if __name__=='__main__':
    try:main()
    except Exception as error:
        write(BASE/'evidence/pilot_gate_error.json',dict(status='failed_CPU_admission',error=repr(error),
              possible_submission_requires_scheduler_inspection=(BASE/'evidence/pilot2000_plan.json').exists()))
        raise
