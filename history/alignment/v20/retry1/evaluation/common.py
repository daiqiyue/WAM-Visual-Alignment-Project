"""Exact40 exposed cases; pure hash gates also work after Torch import."""
from pathlib import Path
from v20.retry1.training_common import ROOT,HERE as BASE,MODE,read,digest
from v18.teacher_contract import sha

HERE=Path(__file__).resolve().parent
PLAN=BASE/'training_plan.json'
MODES=(MODE,)


def source_gate():
    # The training launcher's donor gate deliberately forbids Torch import.
    # Evaluation rechecks the same frozen data/source identity with this pure
    # reader because verify_plan is also called inside the loaded native body.
    training=read(PLAN);parent=read(ROOT/'alignment/v16/training_plan.json')
    assert digest({k:v for k,v in training.items() if k!='identity_sha256'})==training['identity_sha256']
    assert digest({k:v for k,v in parent.items() if k!='identity_sha256'})==parent['identity_sha256']
    assert training['parent_v16_training_plan_sha256']==parent['identity_sha256']
    assert training['modes']==[MODE] and training['expected_trainable_tensors']==336 and training['memory_weight']==.1
    for key in ['training_sequence','evaluation_cases','LR','render_plan_sha256','cache_plan_sha256','cache_admission_sha256']:
        assert training[key]==parent[key],key
    for name,expected in training['sources'].items():assert sha(ROOT/name)==expected,name
    source=read(HERE/'source_plan.json')
    assert digest({k:v for k,v in source.items() if k!='identity_sha256'})==source['identity_sha256']
    assert source['training_plan_sha256']==training['identity_sha256']
    for name,expected in source['sources'].items():assert sha(ROOT/name)==expected,name
    assert source['cases_sha256']==training['evaluation_cases_sha256'] and source['new_rollouts']==40
    ids=[c for shard in source['shards'] for c in shard['case_ids']]
    assert len(ids)==len(set(ids))==40 and set(ids)=={c['case_id'] for c in training['evaluation_cases']}
    assert len(source['shards'])==4 and all(len(s['case_ids'])==10 for s in source['shards'])
    return training,source


def admitted_models():
    training,_=source_gate();proof=read(BASE/f'full_{MODE}_admission.json')
    assert proof['passed'] and proof['plan_sha256']==training['identity_sha256'] and proof['phase']=='full'
    assert len(proof['models'])==1;row=proof['models'][0]
    assert row['steps']==5000 and row['trainable_tensors']==336
    assert row['exact_restore_all_parameters_and_losses'] and row['native_repeat_inference'] and row['finite_optimizer']
    assert row['fixed_C0_reference_stable_at_all_milestones'] and row['no_added_online_teacher_or_projector']
    assert row['coverage_counts']==dict(unique_episodes=308,unique_windows=1987)
    assert sha(row['checkpoint'])==row['checkpoint_sha256']
    smoke=read(BASE/f'smoke_{MODE}_admission.json');assert smoke['passed']
    assert smoke['models'][0]['old336_parameters_exact'] and smoke['models'][0]['old_optimizer_all_fields_exact'] and smoke['models'][0]['old_native_actions_exact']
    assert smoke['models'][1]['four_window_32update_microfit_then_exact_restore']
    return [dict(mode=MODE,training_seed=0,step=5000,checkpoint=row['checkpoint'],shared_checkpoint=str(Path(row['checkpoint']).resolve()),
                 sha256=row['checkpoint_sha256'],CPU_admission_sha256=sha(BASE/f'full_{MODE}_admission.json'))]


def selected_plan(shard=None):
    training,source=source_gate();binding=read(HERE/'binding.json')
    assert digest({k:v for k,v in binding.items() if k!='identity_sha256'})==binding['identity_sha256']
    assert binding['protocol_sha256']==training['identity_sha256'] and binding['evaluation_source_sha256']==source['identity_sha256']
    assert binding['models']==admitted_models()
    cases=training['evaluation_cases']
    if shard is not None:
        assert shard in range(4);ids=source['shards'][shard]['case_ids'];cases=[c for c in cases if c['case_id'] in ids]
        assert [c['case_id'] for c in cases]==ids
    sources=dict(source['sources']);sources[str((HERE/'source_plan.json').relative_to(ROOT))]=sha(HERE/'source_plan.json')
    return dict(training,models=binding['models'],cases=cases,trials_per_model=len(cases),sources=sources,evaluation_source_sha256=source['identity_sha256'])


def model_out():return BASE/'outputs/sharded_eval5000_attempt0'/MODE/'seed0'
def shard_out(shard):return model_out()/f'shard{shard:02d}'

