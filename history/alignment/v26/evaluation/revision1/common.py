"""Same exposed40 cases and immutable80 controls, actual336 restored policy."""
from pathlib import Path
from v26.common import HERE as BASE,ROOT,MODE,NATIVE_MODE,gate,read,sha,digest,checked
from v21.training_common import completed

HERE=Path(__file__).resolve().parent
EV=HERE/'evidence'
ORDER=['background_aug','uniform_memory','covariance_memory']
LABELS=['Background augmentation','Uniform Memory','Relative covariance']
GROUPS=['Clean','OOD','Light','Background','Sensor']


def source_gate():
    training,old=gate()
    scope=checked(BASE/'full/scope_revision1.json')
    source=checked(EV/'source_plan.json')
    assert source['training_plan_sha256']==training['identity_sha256']
    assert source['full_scope_sha256']==scope['identity_sha256']
    assert source['cases_sha256']==old['evaluation_cases_sha256']
    assert source['new_rollouts']==40 and source['reused_reference_rollouts']==80
    assert source['comparison_priority']==scope['comparison_priority']
    assert len({c for s in source['shards'] for c in s['case_ids']})==40
    return training,old,source


def admitted_model():
    training,_,_=source_gate()
    proof=read(BASE/'evidence/full_admission.json')
    assert proof['passed'] and proof['plan_sha256']==training['identity_sha256']
    completed(proof['CPU_job']);completed(proof['GPU_job'])
    assert len(proof['runs'])==1
    run=proof['runs'][0];status=run['status']
    assert run['phase']=='full' and status['updates_completed']==5000
    assert status['resume_test']['passed'] and status['resume_test']['all336_parameters_optimizer_RNG_next_losses_exact']
    assert status['inference_exact_repeat'] and status['no_added_online_module']
    assert sha(run['checkpoint'])==run['checkpoint_sha256']==status['checkpoint_sha256']
    return dict(mode=MODE,training_seed=0,step=5000,checkpoint=run['checkpoint'],
        shared_checkpoint=str(Path(run['checkpoint']).resolve()),sha256=run['checkpoint_sha256'],
        CPU_admission_sha256=sha(BASE/'evidence/full_admission.json'))


def selected_plan(shard=None):
    training,old,source=source_gate()
    proof=read(EV/'CPU_preflight.json')
    assert proof['passed'] and proof['source_plan_sha256']==source['identity_sha256']
    completed(proof['CPU_job'])
    binding=read(EV/'binding.json')
    assert digest({k:v for k,v in binding.items() if k!='identity_sha256'})==binding['identity_sha256']
    assert binding['training_plan_sha256']==training['identity_sha256']
    assert binding['evaluation_source_sha256']==source['identity_sha256']
    assert binding['models']==[admitted_model()]
    cases=old['evaluation_cases']
    if shard is not None:
        assert shard in range(4)
        ids=source['shards'][shard]['case_ids']
        cases=[c for c in cases if c['case_id'] in ids]
        assert [c['case_id'] for c in cases]==ids
    sources=dict(source['sources'])
    sources[str((EV/'source_plan.json').relative_to(ROOT))]=sha(EV/'source_plan.json')
    return dict(old,identity_sha256=training['identity_sha256'],models=binding['models'],cases=cases,
        trials_per_model=len(cases),sources=sources,evaluation_source_sha256=source['identity_sha256'])


def shard_out(shard):
    return BASE/'outputs/sharded_eval5000_attempt0'/MODE/'seed0'/f'shard{shard:02d}'
