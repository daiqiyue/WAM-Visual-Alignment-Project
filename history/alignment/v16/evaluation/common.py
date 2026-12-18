"""Both actual CPU-admitted5000 checkpoints fixed before old40 development trials."""
from pathlib import Path
from v16.prepare_training import ROOT,BASE,PLAN,MODES,sha,digest,read
HERE=Path(__file__).resolve().parent

def protocol():
    value=read(PLAN)
    assert digest({k:v for k,v in value.items() if k!='identity_sha256'})==value['identity_sha256']
    for name,expected in value['sources'].items():assert sha(ROOT/name)==expected,name
    assert value['new_policy_rollouts_planned']==80
    return value

def admitted_models():
    plan=protocol();models=[]
    for mode in MODES:
        path=BASE/f'full_{mode}_admission.json';admission=read(path)
        assert admission['passed'] and admission['phase']=='full' and admission['plan_sha256']==plan['identity_sha256']
        assert len(admission['models'])==1;row=admission['models'][0]
        assert row['mode']==mode and row['steps']==5000 and row['trainable_tensors']==336
        assert row['exact_restore_all_parameters_and_losses'] and row['native_repeat_inference']
        assert row['coverage']['unique_episodes']==308 and row['coverage']['unique_windows']==1987
        assert sha(row['checkpoint'])==row['checkpoint_sha256']
        models.append(dict(mode=mode,training_seed=0,step=5000,checkpoint=row['checkpoint'],
            shared_checkpoint=str(Path(row['checkpoint']).resolve()),sha256=row['checkpoint_sha256'],CPU_admission_sha256=sha(path)))
    return models

def selected_plan():
    plan=protocol();bound=read(HERE/'binding.json')
    assert digest({k:v for k,v in bound.items() if k!='identity_sha256'})==bound['identity_sha256']
    assert bound['protocol_sha256']==plan['identity_sha256'] and bound['models']==admitted_models()
    return dict(plan,models=bound['models'],cases=plan['evaluation_cases'],trials_per_model=40)
