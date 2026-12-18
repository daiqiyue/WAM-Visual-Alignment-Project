"""Lock already verified weights/cases before any new evaluation outcome."""
import collections
import datetime
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = Path(__file__).resolve().parent

def read(p): return json.loads(Path(p).read_text())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(x): return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def write(p,x): Path(p).write_text(json.dumps(x,indent=2)+'\n')

def main():
    assert not (BASE/'evaluation_plan.json').exists()
    old=read(ROOT/'alignment/v73_native_evaluation/case_manifest.json')
    assert old['identity_sha256']==digest({k:v for k,v in old.items() if k!='identity_sha256'})
    cases=[c for c in old['cases'] if c['suite']=='clean']+[c for c in old['cases'] if c['suite']!='clean']
    assert len(cases)==140 and len({c['case_id'] for c in cases})==140
    assert collections.Counter(c['category'] for c in cases)=={'Clean':20,'Light Conditions':40,'Background Textures':40,'Sensor Noise':40}
    assert all(c['suite']=='clean' for c in cases[:20])
    assert {c['case_id']:c for c in cases}=={c['case_id']:c for c in old['cases']}
    for c in cases:
        assert c['variant_previously_exposed'] and sha(c['canonical_start_reference'])==c['canonical_reference_sha256']
    main_plan=read(ROOT/'alignment/v72_native_anchor/main_execution_plan.json')
    models={}
    for arm in ['none','current','future']:
        proof=read(ROOT/f'alignment/v72_native_anchor/{arm}_7500_verified.json')
        assert proof['status']=='completed' and proof['target']==7500 and proof['main_plan_sha256']==main_plan['identity_sha256']
        assert proof['parameters_optimizer_RNG_nextupdate_exact'] and proof['teacher_free_deployment_exact']
        assert sha(proof['checkpoint'])==proof['checkpoint_sha256']
        models[arm]=dict(checkpoint=proof['checkpoint'],sha256=proof['checkpoint_sha256'],step=7500,
            source='Latest common CPU-verified stage at evaluation lock; independent C0,clean training only; no outcome selection')
    manifest=dict(cases=cases,cases_per_model=140,models=list(models),
        inherited_case_manifest_sha256=old['identity_sha256'],
        selection='All140 inherited cases unchanged; stable clean-first order only; no outcome filtering',
        checkpoint_selection='Latest common CPU-verified7500 stage fixed before new outcomes;10000 excluded',
        new_training_updates=0,role='One seed; exposed LIBERO10/Long development subset, not fullPlus/unseenfinal')
    manifest['identity_sha256']=digest(manifest);write(BASE/'case_manifest.json',manifest)
    # Preserve the complete inherited runtime/source closure. Original frozen files stay untouched.
    sources=dict(read(ROOT/'alignment/v73_native_evaluation/probe16_plan.json')['sources'])
    for p in list(BASE.glob('*.py'))+list(BASE.glob('*.sbatch'))+[BASE/'case_manifest.json',BASE/'source_adaptation.json']:
        sources[str(p.relative_to(ROOT))]=sha(p)
    for arm in models:
        p=ROOT/f'alignment/v72_native_anchor/{arm}_7500_verified.json';sources[str(p.relative_to(ROOT))]=sha(p)
    resource_proof=ROOT/'alignment/v73_native_evaluation/resource_h100_v2/probe16_verified.json'
    assert read(resource_proof)['renderer_clean_starts_exact']==10
    sources[str(resource_proof.relative_to(ROOT))]=sha(resource_proof)
    value=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),models=models,cases=cases,
        case_manifest_sha256=manifest['identity_sha256'],sources=sources,
        training_main_plan_sha256=main_plan['identity_sha256'],roles=manifest['role'],
        required_checkpoint_step=7500,online_teacher=False,no_augmentation=True,new_training_updates=0,
        shared_cap_bytes=400000000000,new_asset_reservation_bytes=1200000000,
        excluded_GPU_nodes=read(ROOT/'alignment/v71_csa_evaluation/evaluation_plan.json')['excluded_GPU_nodes'],
        execution_order='Three actual7500 deployment proofs → all three clean shards → all18 OOD shards,regardless success counts',
        maximum_active_evaluation_GPU_jobs=6,
        hold='No training submission or checkpoint change; current10000 segments are outside this evaluation',
        inherited_H100_hardware_proof_sha256=sha(ROOT/'alignment/v73_native_evaluation/resource_h100_v2/probe16_verified.json'))
    value['identity_sha256']=digest(value);write(BASE/'evaluation_plan.json',value)
    write(BASE/'CPU_selection_verified.json',dict(status='completed',case_specs_and_references_exact=True,
        all_three_actual7500_checkpoint_SHA_verified=True,all_protocol_sources_locked=True,
        checkpoint_selection_before_new_outcomes=True,new_rollouts=0,new_training_updates=0,
        evaluation_plan_sha256=value['identity_sha256']))
    print('Locked7500 evaluation',value['identity_sha256'],flush=True)

if __name__=='__main__': main()
