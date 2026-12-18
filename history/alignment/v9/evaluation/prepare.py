"""CPU completion/source/budget guard before one fixed old-development cohort."""
import hashlib
import json
import math
from pathlib import Path
import subprocess

BASE=Path(__file__).resolve().parent
TRAIN=BASE.parent
ROOT=BASE.parents[2]


def read(path):return json.loads(Path(path).read_text())


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(8*1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()


def write(path,value):
    temporary=path.with_suffix('.partial');temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)


def reject(reason,**details):
    write(BASE/'evidence/evaluation_gate.json',dict(decision='not_submitted',reason=reason,**details))
    print(json.dumps(dict(decision='not_submitted',reason=reason)))


def main():
    target=BASE/'evidence/control2000_plan.json'
    if target.exists():
        print('Existing evaluation protocol: inspect scheduler/comment before any recovery; no duplicate submission')
        return
    preflight=BASE/'evidence/entry_preflight.json'
    if not preflight.exists() or read(preflight)['status']!='passed_CPU_native_evaluation_bindings':
        reject('CPU_evaluation_preflight_not_passed');return
    assert read(preflight)['source_sha256']==sha(BASE/'preflight_cpu.py')
    training=read(TRAIN/'evidence/pilot2000_plan.json')
    for name,h in training['sources'].items():assert sha(ROOT/name)==h,name
    split=read(ROOT/'dataset_split_v3.json');assert sha(ROOT/'dataset_split_v3.json')==training['dataset_split_sha256']
    jobs=read(TRAIN/'evidence/jobs.json');job=jobs['full_training_job'];assert job.isdigit()
    raw=subprocess.run(['scontrol','show','job','-o',job],check=True,capture_output=True,text=True,timeout=20).stdout
    fields=dict(p.split('=',1) for p in raw.split() if '=' in p)
    if fields['JobState'] not in ['COMPLETED','TIMEOUT'] or fields['Restarts']!='0':
        reject('training_scheduler_not_terminal',state=fields['JobState'],job_id=job);return
    raw=subprocess.run(['sacct','-j',job,'--format=JobIDRaw,State,ElapsedRaw,ExitCode','-n','-P'],
                       check=True,capture_output=True,text=True,timeout=20).stdout
    primary=next(line.split('|') for line in raw.splitlines() if line.startswith(job+'|'))
    cost=int(primary[2]);smoke=read(TRAIN/'evidence/pilot_admission.json')['actual_smoke_GPU_seconds']
    cap=training['GPU_caps_seconds']['evaluation']
    if smoke+cost+cap>18000:
        reject('actual_training_plus_full_evaluation_exceeds_cap',actual_smoke=smoke,actual_training=cost);return
    for mode in training['modes']:
        p=TRAIN/'outputs'/training['labels']['full']/mode/'seed0/status.json'
        s=read(p) if p.exists() else None
        if not(s and s['status']=='completed' and s['updates_completed']==2000 and
               s['resume_test']['passed'] and s['inference_test']['exact_repeat']):
            reject('training_component_not_complete',mode=mode,status=s);return
    import torch
    torch.set_num_threads(1);assert not torch.cuda.is_initialized()
    eligible={e['episode_index'] for e in split['episodes'] if e['split']=='train' and e['length']>=9}
    validation={e['episode_index'] for e in split['episodes'] if e['split']=='validation'}
    models=[];audits=[];samples=[];augmentations=[];initial=[]
    prefix_fields=['sample','action_loss','clean_action_loss','augmented_action_loss','alignment_loss',
                   'video_loss','grad_norm','augmentation','alignment_weight']
    for mode in training['modes']:
        out=TRAIN/'outputs'/training['labels']['full']/mode/'seed0'
        state=read(out/'status.json');init=read(out/'initialization.json');initial.append(init['initial_action_and_bridge_sha256'])
        assert state['resume_test']['parameter_max_abs_difference']==0
        assert state['inference_test']['shape']==[8,7] and state['inference_test']['routing']==list(range(8))*4
        assert read(out/'initial_parity.json')['passed'] and read(out/'restore_loss_checks.json')['passed']
        for name,h in training['sources'].items():assert sha(out/'source_snapshot_complete'/name)==h,name
        rows=[json.loads(line) for line in (out/'updates.jsonl').read_text().splitlines()]
        assert [r['step'] for r in rows]==list(range(1,2001))
        assert all(r['alignment_weight']==(0. if mode=='augmentation_only' else .1) for r in rows)
        assert all(math.isfinite(r[k]) for r in rows for k in ['action_loss','alignment_loss','grad_norm'])
        assert all(not r['augmentation']['uses_future'] and not r['augmentation']['diagnostic_override'] for r in rows)
        reference=TRAIN/'outputs'/training['labels']['smoke']/mode/'seed0/updates.jsonl'
        first=[json.loads(line) for line in reference.read_text().splitlines()]
        for a,b in zip(first,rows[:16]):assert all(a[k]==b[k] for k in prefix_fields)
        assert len(first)==16
        samples.append([r['sample'] for r in rows]);augmentations.append([r['augmentation'] for r in rows])
        path=out/'step_02000_locked.pt';payload=torch.load(path,map_location='cpu',weights_only=False)
        assert payload['step']==2000 and payload['initialization']==init
        assert all(torch.isfinite(x).all() for x in payload['parameters'].values())
        assert all(torch.isfinite(x).all() for s in payload['optimizer']['state'].values()
                   for x in s.values() if isinstance(x,torch.Tensor))
        assert set(payload['coverage']['episodes'])==eligible and not(eligible & validation)
        assert set(payload['coverage']['windows'])==set(samples[-1])
        metrics=read(out/'validation_02000.json')
        assert metrics['windows']==20 and metrics['episodes']==10
        assert all(math.isfinite(metrics[k]) for k in ['mean_action_loss','mean_augmented_action_loss','mean_alignment_loss'])
        models.append(dict(mode=mode,training_seed=0,step=2000,checkpoint=str(path),
                           shared_checkpoint=str(path.resolve()),sha256=sha(path)))
        audits.append(dict(mode=mode,coverage=payload['coverage'],validation=metrics,
            prefix16_exact=True,parameters_optimizer_finite=True,restore_sampling_passed=True,
            actual_video_FM_updates=sum(r['video_loss'] is not None for r in rows)))
        del payload
    assert samples[0]==samples[1] and augmentations[0]==augmentations[1] and len(set(initial))==1
    cases=training['planned_development_cases'];assert len(cases)==40
    assert not any(c['spec'].get('init_state_id',0) in [7,8] for c in cases)
    changes=read(TRAIN/'evidence/verified_evaluation_adaptations.json')
    for r in changes['records']:
        text=(ROOT/r['source']).read_text();assert sha(ROOT/r['source'])==r['source_sha256']
        for replacement in r['replacements']:text=text.replace(replacement['from'],replacement['to'])
        assert text==(ROOT/r['target']).read_text() and sha(ROOT/r['target'])==r['target_sha256']
    sources=dict(training['sources'])
    for p in BASE.glob('*'):
        if p.suffix in ['.py','.sbatch']:sources[str(p.relative_to(ROOT))]=sha(p)
    plan=dict(models=models,cases=cases,trials_per_model=40,max_new_rollouts=80,sources=sources,
        max_GPU_seconds=cap,actual_smoke_GPU_seconds=smoke,actual_training_GPU_seconds=cost,
        cumulative_cohort_max_GPU_seconds=smoke+cost+cap,training_plan_sha256=training['identity_sha256'],
        role='v9 2000 single-seed exposed development; not v3 final, heldout, or full LIBERO-Plus',
        real_policy_failures_never_rerun=True)
    plan['identity_sha256']=hashlib.sha256(json.dumps(plan,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    write(BASE/'evidence/completed_training_audit.json',dict(status='completed',job_id=job,
        enclosing_scheduler_state=primary[1],training_GPU_seconds=cost,raw_sacct=raw,
        shared_initial_head=initial[0],shared_sampling_and_augmentation=True,audits=audits))
    write(target,plan)
    write(BASE/'evidence/evaluation_gate.json',dict(decision='prepared_submission_pending',plan_sha256=plan['identity_sha256']))
    reply=subprocess.run(['sbatch','--parsable','--comment='+plan['identity_sha256'],str(BASE/'evaluate.sbatch')],
                         cwd=ROOT,check=True,capture_output=True,text=True,timeout=30)
    eval_job=reply.stdout.strip().split(';')[0];assert eval_job.isdigit()
    result=dict(decision='submitted_not_completed',job_id=eval_job,plan_sha256=plan['identity_sha256'])
    write(BASE/'evidence/evaluation_gate.json',result)
    reply=subprocess.run(['sbatch','--parsable','--dependency=afterany:'+eval_job,str(BASE/'report.sbatch')],
                         cwd=ROOT,check=True,capture_output=True,text=True,timeout=30)
    result['CPU_summary_job']=reply.stdout.strip().split(';')[0]
    write(BASE/'evidence/evaluation_gate.json',result);print(json.dumps(result))


if __name__=='__main__':
    try:main()
    except Exception as error:
        write(BASE/'evidence/gate_error.json',dict(status='failed_CPU_evaluation_gate',error=repr(error),
              possible_submission_requires_scheduler_inspection=(BASE/'evidence/control2000_plan.json').exists()))
        raise
