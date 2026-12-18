"""Independent evaluation source lock and completed340-tensor model admission."""
from pathlib import Path
from v18.training_common import ROOT,HERE as BASE,PLAN,MODES,OLD_MODES,load_plan,read,sha,digest

HERE=Path(__file__).resolve().parent


def source_gate():
    training=load_plan();own=read(HERE/'source_plan.json')
    assert digest({k:v for k,v in own.items() if k!='identity_sha256'})==own['identity_sha256']
    assert own['training_plan_sha256']==training['identity_sha256']
    for name,value in own['sources'].items():assert sha(ROOT/name)==value,name
    assert own['cases_sha256']==training['evaluation_cases_sha256'] and own['new_rollouts']==80
    return training,own


def admitted_models():
    plan,_=source_gate();models=[]
    for mode in MODES:
        proof=read(BASE/f'full_{mode}_admission.json')
        assert proof['passed'] and proof['plan_sha256']==plan['identity_sha256'] and proof['phase']=='full'
        assert len(proof['models'])==1;row=proof['models'][0]
        assert row['mode']==mode and row['steps']==5000 and row['trainable_tensors']==340 and row['exact_restore_all_parameters_and_losses']
        assert row['native_repeat_inference'] and row['finite_optimizer'] and row['no_future_teacher_input']
        assert row['coverage']['unique_episodes']==308 and row['coverage']['unique_windows']==1987
        assert sha(row['checkpoint'])==row['checkpoint_sha256']
        smoke=read(BASE/f'smoke_{mode}_admission.json')
        assert smoke['passed'] and smoke['models'][0]['old336_parameters_exact'] and smoke['models'][0]['old_optimizer_moments_exact'] and smoke['models'][0]['old_native_actions_exact']
        models.append(dict(mode=mode,training_seed=0,step=5000,checkpoint=row['checkpoint'],
                           shared_checkpoint=str(Path(row['checkpoint']).resolve()),sha256=row['checkpoint_sha256'],
                           CPU_admission_sha256=sha(BASE/f'full_{mode}_admission.json')))
    return models


def selected_plan():
    plan,source=source_gate();binding=read(HERE/'binding.json')
    assert digest({k:v for k,v in binding.items() if k!='identity_sha256'})==binding['identity_sha256']
    assert binding['protocol_sha256']==plan['identity_sha256'] and binding['evaluation_source_sha256']==source['identity_sha256']
    assert binding['models']==admitted_models()
    # The unchanged native resume contract includes its sources dictionary.
    # Bind the later evaluation source lock as well as the training sources.
    sources=dict(source['sources']);sources[str((HERE/'source_plan.json').relative_to(ROOT))]=sha(HERE/'source_plan.json')
    value=dict(plan);value.update(models=binding['models'],cases=plan['evaluation_cases'],trials_per_model=40,
                                 sources=sources,evaluation_source_sha256=source['identity_sha256'])
    return value
