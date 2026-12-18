"""Bind all four new completed models before any new policy outcome."""
from pathlib import Path
from v17.prepare_training import ROOT,BASE,PLAN,MODES,sha,digest,read
HERE=Path(__file__).resolve().parent

def protocol():
    value=read(PLAN);assert digest({k:v for k,v in value.items() if k!='identity_sha256'})==value['identity_sha256']
    for name,expected in value['sources'].items():assert sha(ROOT/name)==expected,name
    assert value['new_policy_rollouts_planned']==160 and value['new_training_seeds']==[1,2]
    return value

def admitted_models():
    plan=protocol();models=[]
    for seed in plan['new_training_seeds']:
        for mode in MODES:
            path=BASE/f'full_{mode}_seed{seed}_admission.json';proof=read(path)
            assert proof['passed'] and proof['phase']=='full' and proof['training_seed']==seed and proof['plan_sha256']==plan['identity_sha256']
            assert len(proof['models'])==1;row=proof['models'][0]
            assert row['mode']==mode and row['training_seed']==seed and row['steps']==5000 and row['trainable_tensors']==336
            assert row['exact_restore_all_parameters_and_losses'] and row['native_repeat_inference']
            assert row['coverage']['unique_episodes']==308 and row['coverage']['unique_windows']==1987
            assert sha(row['checkpoint'])==row['checkpoint_sha256']
            models.append(dict(mode=mode,training_seed=seed,step=5000,checkpoint=row['checkpoint'],
                shared_checkpoint=str(Path(row['checkpoint']).resolve()),sha256=row['checkpoint_sha256'],CPU_admission_sha256=sha(path)))
    return models

def selected_plan():
    plan=protocol();binding=read(HERE/'binding.json')
    assert digest({k:v for k,v in binding.items() if k!='identity_sha256'})==binding['identity_sha256']
    assert binding['protocol_sha256']==plan['identity_sha256'] and binding['models']==admitted_models()
    return dict(plan,models=binding['models'],cases=plan['evaluation_cases'],trials_per_model=40)
