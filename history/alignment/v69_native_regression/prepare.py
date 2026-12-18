import json
from .common import BASE,ROOT,ASSETS,digest,now,sha,write


def main():
    assert not (BASE/'evaluation_plan.json').exists()
    prior=json.loads((ROOT/'alignment/v67_arps/evaluation_plan.json').read_text())
    audit=json.loads((ROOT/'alignment/v68_interface_audit/audit_result.json').read_text())
    assert audit['status']=='completed' and audit['strict_training_deployment_parity'] and audit['all40_existing_first_action_chunks_exact']
    cases=[c for c in prior['cases'] if c['suite']=='clean']
    assert len(cases)==20 and len({c['task_index'] for c in cases})==10
    model=dict(prior['models']['none'],arm='native_restore')
    assert sha(model['checkpoint'])==model['sha256']
    sources=dict(prior['sources'])
    for q in BASE.glob('*.py'):sources[str(q.relative_to(ROOT))]=sha(q)
    p=dict(created_utc=now(),purpose='zero-update nativeH17 memory restoration clean regression before further alignment training',
        model=model,cases=cases,selection='all20 previously exposed clean development cases from v67, no outcome selection',
        shards=4,cases_per_shard=5,policy_seed=7,checkpoint_step=20000,new_training_updates=0,max_new_rollouts=20,
        no_OOD_evaluation=True,no_new_teacher=True,no_augmentation=True,
        changes='only learned32 memory -> nativeH17 current+future784; retain trained video/actionLoRA and all other protocols',
        evaluation_scope='diagnostic clean development; not v3 final or benchmark submission',
        original_v67_plan_sha256=prior['identity_sha256'],v68_audit_sha256=sha(ROOT/'alignment/v68_interface_audit/audit_result.json'),
        shared_cap_bytes=400000000000,additional_asset_reservation_bytes=500000000,
        actual_success_or_step_limit_is_final=True,infrastructure_failures_separate=True,sources=sources,
        excluded_GPU_nodes=json.loads((ROOT/'alignment/v67_arps/experiment_plan.json').read_text())['excluded_GPU_nodes'])
    p['identity_sha256']=digest(p);write(BASE/'evaluation_plan.json',p)
    print(json.dumps(dict(status='fixed',cases=20,source_files=len(sources),plan_sha256=p['identity_sha256'])),flush=True)


if __name__=='__main__':main()
