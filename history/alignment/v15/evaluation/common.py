"""Fixed40 protocol with completed exact2000 checkpoint bound before first case."""
from pathlib import Path
from v15.prepare_training import ROOT,BASE,PARENT,PLAN,MODES,sha,digest,read

HERE=Path(__file__).resolve().parent


def protocol():
    value=read(PLAN)
    assert digest({k:v for k,v in value.items() if k!='identity_sha256'})==value['identity_sha256']
    for name,expected in value['sources'].items():assert sha(ROOT/name)==expected,name
    assert value['new_policy_rollouts_planned']==40 and value['reuse_parent_valid_rollouts']==120
    return value


def admitted_model():
    plan=protocol();mode=MODES[0];path=BASE/f'full_{mode}_admission.json'
    admission=read(path);assert admission['passed'] and admission['phase']=='full'
    assert admission['plan_sha256']==plan['identity_sha256'] and len(admission['models'])==1
    row=admission['models'][0]
    assert row['mode']==mode and row['steps']==2000 and row['trainable_tensors']==336
    assert row['exact_restore_all_parameters_and_losses'] and row['native_repeat_inference']
    assert row['coverage']['unique_episodes']==308 and row['coverage']['unique_windows']==1987
    assert sha(row['checkpoint'])==row['checkpoint_sha256']
    return dict(mode=mode,training_seed=0,step=2000,checkpoint=row['checkpoint'],
        shared_checkpoint=str(Path(row['checkpoint']).resolve()),sha256=row['checkpoint_sha256'],CPU_admission_sha256=sha(path))


def selected_plan():
    plan=protocol();bound=read(HERE/'binding.json')
    assert digest({k:v for k,v in bound.items() if k!='identity_sha256'})==bound['identity_sha256']
    assert bound['protocol_sha256']==plan['identity_sha256'] and bound['model']==admitted_model()
    return dict(plan,models=[bound['model']],cases=plan['evaluation_cases'],trials_per_model=40)
