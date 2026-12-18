"""Outcome-independent development cases now; actual20k model hashes only later."""
import argparse,json
from v33.common import ROOT,SHARED,sha,digest,write,now
from .common import BASE,ARMS,binding

def sources():
    p=json.loads((ROOT/'alignment/v72_native_anchor/main_execution_plan.json').read_text());s=dict(p['sources'])
    for f in BASE.glob('*.py'):s[str(f.relative_to(ROOT))]=sha(f)
    for f in BASE.glob('*.sbatch'):s[str(f.relative_to(ROOT))]=sha(f)
    for f in ['case_manifest.json','CPU_contracts_completed.json']:
        if (BASE/f).exists():s[str((BASE/f).relative_to(ROOT))]=sha(BASE/f)
    s['alignment/v72_native_anchor/main_execution_plan.json']=sha(ROOT/'alignment/v72_native_anchor/main_execution_plan.json')
    s['alignment/v68_interface_audit/capture_clean.py']=sha(ROOT/'alignment/v68_interface_audit/capture_clean.py')
    s['alignment/v68_interface_audit/prepare.py']=sha(ROOT/'alignment/v68_interface_audit/prepare.py')
    if (BASE/'renderer_clean/diagnostic_plan.json').exists():
        s[str((BASE/'renderer_clean/diagnostic_plan.json').relative_to(ROOT))]=sha(BASE/'renderer_clean/diagnostic_plan.json')
    return s

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--phase',choices=['cases','probe16','evaluation20k'],required=True);args=parser.parse_args()
    p=json.loads((ROOT/'alignment/v72_native_anchor/main_execution_plan.json').read_text())
    if args.phase=='cases':
        assert not (BASE/'case_manifest.json').exists();cases=json.loads(json.dumps(p['fixed_development_cases']))
        for c in cases:
            c['exposure']='previously exposed development, including completedCSA140; never unseenfinal'
            c['variant_previously_exposed']=True
            reference=SHARED/'assets/cosmos_visual_alignment/v34_action_sensitive_alignment/canonical_starts'/f'{c["case_id"]}.json'
            assert reference.exists();c['canonical_start_reference']=str(reference);c['canonical_reference_sha256']=sha(reference)
        value=dict(utc=now(),cases=cases,cases_per_model=140,planned_models=list(ARMS),planned_new_rollouts=420,
            source_main_plan_sha256=p['identity_sha256'],checkpoint_selection='fixed20000 afterCPUaudit; no OOD-based choice',
            role='one-seed previously exposedLIBERO10/Long development subset, not fullPlus or unseenfinal',
            selection='exact inherited main140 cases; no selection by model outcomes; only exposure metadata corrected',
            cases_per_shard=20,shards=7,spec_seed=7,reset_counter_cache_RNG_every_trial=True,
            valid_step_limit_failures_never_rerun=True,trajectory_pairing='initialstate and seedrules only; trajectories naturally diverge')
        value['identity_sha256']=digest(value);write(BASE/'case_manifest.json',value);return
    manifest=json.loads((BASE/'case_manifest.json').read_text())
    assert manifest['identity_sha256']==digest({k:v for k,v in manifest.items() if k!='identity_sha256'})
    if args.phase=='probe16':
        assert not (BASE/'probe16_plan.json').exists()
        q=json.loads((ROOT/'alignment/v72_native_anchor/qualification_verified.json').read_text());assert q['status']=='completed'
        raw=json.loads((ROOT/'alignment/v72_native_anchor/qualification_completed.json').read_text())
        models={a:dict(checkpoint=raw['arms'][a]['checkpoint'],sha256=raw['arms'][a]['checkpoint_sha256'],step=16,source='retained16 qualification, zero extra optimization') for a in ARMS}
        starts=[c for c in manifest['cases'] if c['suite']=='clean' and c['spec']['init_state_id']==7]
        assert len(starts)==10
        write(BASE/'renderer_clean/diagnostic_plan.json',dict(initial_capture_cases=starts,policy_actions=0,new_rollouts=0,
            selection='one existing clean state7 per task; no outcome selection',scope='H200 exact rendering/physics portability, not policy success'))
        filename='probe16_plan.json';roles='transport/deployment only, no control success evidence; does not admit20k models'
    else:
        assert not (BASE/'evaluation_plan.json').exists()
        finished=json.loads((ROOT/'alignment/v72_native_anchor/main_all_verified.json').read_text());assert finished['status']=='completed'
        assert finished['main_plan_sha256']==p['identity_sha256']
        models={}
        for a in ARMS:
            proof=json.loads((ROOT/f'alignment/v72_native_anchor/{a}_20000_verified.json').read_text())
            assert proof['status']=='completed' and proof['main_plan_sha256']==p['identity_sha256'] and proof['target']==20000
            models[a]=dict(checkpoint=proof['checkpoint'],sha256=proof['checkpoint_sha256'],step=20000,source='own independentC0 clean20k lockedendpoint')
        filename='evaluation_plan.json';roles=manifest['role']
    for m in models.values():assert sha(m['checkpoint'])==m['sha256']
    value=dict(utc=now(),models=models,cases=manifest['cases'],case_manifest_sha256=manifest['identity_sha256'],sources=sources(),
        training_main_plan_sha256=p['identity_sha256'],roles=roles,online_teacher=False,no_augmentation=True,
        new_training_updates=0,shared_cap_bytes=400000000000,new_asset_reservation_bytes=1200000000,
        excluded_GPU_nodes=json.loads((ROOT/'alignment/v71_csa_evaluation/evaluation_plan.json').read_text())['excluded_GPU_nodes'])
    value['identity_sha256']=digest(value);write(BASE/filename,value)
    print('Prepared',filename,value['identity_sha256'],flush=True)
if __name__=='__main__':main()
