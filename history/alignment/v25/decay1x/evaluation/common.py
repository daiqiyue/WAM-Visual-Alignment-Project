"""Fixed exposed40 cases and80 read-only matched references, no final/reserved tests."""
from pathlib import Path
from v25.decay1x.common import HERE as BASE, ROOT, MODE, gate, read, sha, digest, checked
from v21.training_common import completed

HERE=Path(__file__).resolve().parent
EV=HERE/'evidence'
ORDER=['background_aug','uniform_memory','domain_adversarial_decay']
LABELS=['Background augmentation','Uniform Memory','Domain adversarial decay']
GROUPS=['Clean','OOD','Light','Background','Sensor']


def source_gate():
    training,old=gate();source=checked(EV/'source_plan.json')
    assert source['training_plan_sha256']==training['identity_sha256']
    assert source['cases_sha256']==digest(old['evaluation_cases'])
    assert len({c for s in source['shards'] for c in s['case_ids']})==40
    assert source['new_rollouts']==40 and source['reference_rollouts']==80
    return training,old,source


def admitted_model():
    training,_,_=source_gate();proof=read(BASE/'evidence/full_admission.json')
    assert proof['passed'] and proof['plan_sha256']==training['identity_sha256'] and len(proof['runs'])==1
    for job in proof['jobs']:completed(job)
    item=proof['runs'][0];status=item['status'];path=item['checkpoint']
    assert status['resume_test']['passed'] and status['inference_classifier_removal_exact']
    assert status['updates_completed']==5000 and sha(path)==status['checkpoint_sha256']
    return dict(mode=MODE,training_seed=0,step=5000,checkpoint=path,sha256=sha(path),
        shared_checkpoint=str(Path(path).resolve()),CPU_admission_sha256=sha(BASE/'evidence/full_admission.json'))


def selected_plan(shard=None):
    training,old,source=source_gate();proof=read(EV/'CPU_preflight.json')
    assert proof['passed'] and proof['source_plan_sha256']==source['identity_sha256'];completed(proof['CPU_job'])
    binding=read(EV/'binding.json')
    assert digest({k:v for k,v in binding.items() if k!='identity_sha256'})==binding['identity_sha256']
    assert binding['models']==[admitted_model()] and binding['evaluation_source_sha256']==source['identity_sha256']
    cases=old['evaluation_cases']
    if shard is not None:
        assert shard in range(4);ids=source['shards'][shard]['case_ids']
        cases=[c for c in cases if c['case_id'] in ids];assert [c['case_id'] for c in cases]==ids
    sources=dict(source['sources']);sources[str((EV/'source_plan.json').relative_to(ROOT))]=sha(EV/'source_plan.json')
    return dict(old,identity_sha256=training['identity_sha256'],models=binding['models'],cases=cases,
        trials_per_model=len(cases),sources=sources,evaluation_source_sha256=source['identity_sha256'])


def shard_out(shard):
    return BASE/'outputs/sharded_eval5000_attempt0'/MODE/'seed0'/f'shard{shard:02d}'
