from pathlib import Path
from v27.revision1.common import HERE as BASE,ROOT,MODES,gate,read,sha,digest,checked,completed

HERE=Path(__file__).resolve().parent
EV=HERE/'evidence'
ORDER=['old_aug','old_memory','full_aug','full_memory']
LABELS=['LoRA Aug','LoRA Memory','Full action Aug','Full action Memory']
GROUPS=['Clean','OOD','Light','Background','Sensor']
REFERENCES=ROOT/'alignment/v26/evaluation/revision2/evidence/references.json'


def source_gate():
    training,parent=gate();source=checked(EV/'source_plan.json')
    assert source['training_plan_sha256']==training['identity_sha256']
    assert source['cases_sha256']==parent['evaluation_cases_sha256']
    assert sha(REFERENCES)==source['references_sha256']
    proof=read(EV/'CPU_preflight.json')
    assert proof['passed'] and proof['source_plan_sha256']==source['identity_sha256']
    completed(proof['CPU_job'])
    return training,parent,source


def admitted_models():
    plan,_,_=source_gate();proof=read(BASE/'evidence/full_admission.json')
    assert proof['passed'] and proof['plan_sha256']==plan['identity_sha256']
    completed(proof['CPU_job']);assert len(proof['runs'])==2
    models=[]
    for mode in MODES:
        run=next(r for r in proof['runs'] if r['mode']==mode);completed(run['GPU_job'])
        assert run['phase']=='full' and run['status']['updates_completed']==5000
        assert run['status']['resume_test']['all_model_and_master_weights_moments_RNG_next_losses_exact']
        assert sha(run['checkpoint'])==run['checkpoint_sha256']
        models.append(dict(mode=mode,training_seed=0,step=5000,checkpoint=run['checkpoint'],
            shared_checkpoint=str(Path(run['checkpoint']).resolve()),sha256=run['checkpoint_sha256'],
            trainable_tensors=run['status']['resume_test']['trainable_tensors']))
    return models


def selected_plan(shard=None):
    training,parent,source=source_gate();binding=checked(EV/'binding.json')
    assert binding['models']==admitted_models()
    assert binding['evaluation_source_sha256']==source['identity_sha256']
    cases=parent['evaluation_cases']
    if shard is not None:
        assert shard in range(4);ids=source['shards'][shard]['case_ids']
        cases=[c for c in cases if c['case_id'] in ids];assert [c['case_id'] for c in cases]==ids
    sources=dict(source['sources']);sources[str((EV/'source_plan.json').relative_to(ROOT))]=sha(EV/'source_plan.json')
    return dict(parent,identity_sha256=training['identity_sha256'],models=binding['models'],
        cases=cases,trials_per_model=len(cases),sources=sources,evaluation_source_sha256=source['identity_sha256'])


def shard_out(mode,shard):
    assert mode in MODES and shard in range(4)
    return BASE/'outputs/sharded_eval5000_attempt0'/mode/'seed0'/f'shard{shard:02d}'
