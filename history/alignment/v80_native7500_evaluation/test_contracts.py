"""Existing real rollout fixture, deliberate corruption, no GPU/new policy trials."""
import copy,json,shutil,tempfile
from pathlib import Path
from .evaluate import validate_result
from .common import BASE,ROOT,sha,write,now,digest

def main():
    manifest=json.loads((BASE/'case_manifest.json').read_text())
    assert manifest['identity_sha256']==digest({k:v for k,v in manifest.items() if k!='identity_sha256'})
    old=json.loads((ROOT/'alignment/v71_csa_evaluation/evaluation_plan.json').read_text())
    fields=['case_id','suite','spec','task_index','category']
    assert {c['case_id']:{k:c[k] for k in fields} for c in manifest['cases']}=={c['case_id']:{k:c[k] for k in fields} for c in old['cases']}
    assert len({c['case_id'] for c in manifest['cases']})==140
    for c in manifest['cases']:
        assert c['variant_previously_exposed'] is True and sha(c['canonical_start_reference'])==c['canonical_reference_sha256']
    case=old['cases'][0];model=dict(arm='csa_attention',**old['models']['csa_attention'])
    source=ROOT/'alignment/v71_csa_evaluation/results/rollouts.csv'
    import csv
    rows=list(csv.DictReader(source.open()))
    row=next(r for r in rows if r['case_id']==case['case_id'])
    original=Path(row['metadata']).parent;result=json.loads((original/'metadata.json').read_text())
    rejected=[]
    with tempfile.TemporaryDirectory(prefix='v73_contracts_',dir='/tmp') as name:
        dest=Path(name)
        for f in ['trial_contract.json','action_trace.jsonl','reset.json','canonical_start_guard.json','raw_initial_state_guard.json']:
            shutil.copyfile(original/f,dest/f)
        validate_result(dest,result,case,model,old)
        actual_failure=next(r for r in rows if int(r['success'])==0)
        failure_dest=Path(actual_failure['metadata']).parent
        failure_metadata=json.loads((failure_dest/'metadata.json').read_text())
        failure_case=next(c for c in old['cases'] if c['case_id']==actual_failure['case_id'])
        assert failure_metadata['success'] is False and failure_metadata['steps']==520
        validate_result(failure_dest,failure_metadata,failure_case,model,old)
        bad=copy.deepcopy(result);bad['success']=None
        try:validate_result(dest,bad,case,model,old)
        except AssertionError:rejected.append('null_success')
        else:raise AssertionError('Infrastructure outcome accepted as policy result')
        for f,key,value in [('reset.json','RNG_seed',8),('trial_contract.json','checkpoint_sha256','0'*64)]:
            saved=(dest/f).read_text();j=json.loads(saved);j[key]=value;(dest/f).write_text(json.dumps(j))
            try:validate_result(dest,result,case,model,old)
            except AssertionError:rejected.append(key)
            else:raise AssertionError('Corruption unexpectedly accepted: '+key)
            (dest/f).write_text(saved)
        trace=[json.loads(s) for s in (dest/'action_trace.jsonl').read_text().splitlines()];trace[0]['counter_before']=1
        (dest/'action_trace.jsonl').write_text('\n'.join(json.dumps(s) for s in trace)+'\n')
        try:validate_result(dest,result,case,model,old)
        except AssertionError:rejected.append('counter_before')
        else:raise AssertionError('Wrong counter accepted')
    write(BASE/'CPU_contracts_completed.json',dict(status='completed',utc=now(),CUDA=False,
        inherited140_case_specs_exact=True,all_canonical_sources_SHA_verified=True,
        old_real_fixture=str(original),valid_result_accepted=True,real_policy_failure_accepted=True,
        actual_step_limit_failure_case=actual_failure['case_id'],step_limit=520,
        deliberate_corruptions_rejected=rejected,new_rollouts=0,new_model_performance_measured=False))
    print('CPU case/contract/reset guards passed on existing real fixture and corruption checks',flush=True)
if __name__=='__main__':main()
