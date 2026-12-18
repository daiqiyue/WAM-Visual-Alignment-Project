"""Exact, outcome-independent qualification of the existing native20k control."""
import json
import torch
from v33.common import ROOT,sha,write,now
from v34.verify_training import same_values
from v6.data import Windows
from v6.checkpoint import source_identity
from .core import BASE,plan

def main():
    torch.set_num_threads(1);p=plan()
    oldroot=ROOT/'alignment/v34/outputs/baseline_smoke_attempt0/warm_baseline/seed0'
    newroot=BASE/'qualification_attempt0/none'
    assert json.loads((newroot/'GPU_completed.json').read_text())['status']=='completed'
    old=torch.load(oldroot/'step_00016_locked.pt',map_location='cpu',weights_only=False)
    new=torch.load(newroot/'latest.pt',map_location='cpu',weights_only=False)
    assert old['step']==new['step']==16
    checks=dict(parameter_names_equal=set(old['parameters'])==set(new['parameters']),
        checkpoint_sources_equal=old['sources']==new['sources']==source_identity(),
        C0_equal=old['initialization']['C0']==new['initialization']['C0'],
        original_action_and_bridge_initial_equal=old['initialization']['initial_action_and_bridge_sha256']==new['initialization']['initial_action_and_bridge_sha256'],
        optimizer_exact=same_values(old['optimizer'],new['optimizer']),
        RNG_exact=same_values(old['rng'],new['rng']),
        coverage_exact=same_values(old['coverage'],new['coverage']))
    differences=[]
    if checks['parameter_names_equal']:
        for name,value in old['parameters'].items():
            other=new['parameters'][name]
            if not torch.equal(value,other):differences.append(dict(name=name,max_abs=float((value.float()-other.float()).abs().max())))
    checks['all_parameters_bitexact']=checks['parameter_names_equal'] and not differences
    rows_old=[json.loads(s) for s in (oldroot/'updates.jsonl').read_text().splitlines()]
    rows_new=[json.loads(s) for s in (newroot/'updates.jsonl').read_text().splitlines()]
    fields=['sample','action_loss','video_loss','grad_norm']
    checks['all16_update_records_exact']=all({k:a[k] for k in fields}=={k:b[k] for k in fields} for a,b in zip(rows_old,rows_new)) and len(rows_old)==len(rows_new)==16
    model=json.loads((ROOT/'alignment/v34/evaluation_models.json').read_text())['models']['baseline']
    endpoint=torch.load(model['checkpoint'],map_location='cpu',weights_only=False)
    assert sha(model['checkpoint'])==model['sha256']
    checks['endpoint_same_trainable_keys']=set(endpoint['parameters'])==set(new['parameters'])
    checks['endpoint_original_source_contract']=endpoint['sources']==source_identity()
    checks['endpoint_native_C0_initialization']=endpoint['initialization']==old['initialization']
    checks['endpoint_all_parameters_FP32_finite']=all(v.dtype==torch.float32 and torch.isfinite(v).all() for v in endpoint['parameters'].values())
    checks['endpoint_optimizer_protocol']=all(g['lr']==1e-5 and tuple(g['betas'])==(.9,.95) and g['weight_decay']==1e-8 for g in endpoint['optimizer']['param_groups'])
    data=Windows('train');expected={f"episode{data.spec(i)['episode_index']}:frame{data.spec(i)['frame']}" for i in range(20000)}
    checks['endpoint_20k_clean_coverage']=endpoint['step']==20000 and set(endpoint['coverage']['windows'])==expected and len(endpoint['coverage']['episodes'])==308
    admitted=all(checks.values())
    write(BASE/'control_reuse_audit.json',dict(status='completed',utc=now(),admitted=admitted,
        checks=checks,parameter_differences=differences,old16=str(oldroot/'step_00016_locked.pt'),new16=str(newroot/'latest.pt'),
        checkpoint=model['checkpoint'],checkpoint_sha256=model['sha256'],main_steps=20000,
        rule='all listed checks exact; no tolerance selected after looking; compare contracts/state only, no OOD outcomes',
        reuse_role='native none20k and existing matched140 cases only' if admitted else 'not admitted; do not silently reuse',
        policy_optimizer_updates_added=0))
    print('Existing native control exact reuse admitted:',admitted,flush=True)
if __name__=='__main__':main()
