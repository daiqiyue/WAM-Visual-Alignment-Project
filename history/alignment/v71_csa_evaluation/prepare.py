import json
from v33.common import ROOT,SHARED,digest,sha,write,now
from v65.common import execution_plan

BASE=ROOT/'alignment/v71_csa_evaluation'


def main():
    assert not (BASE/'evaluation_plan.json').exists()
    source=execution_plan();proof=json.loads((ROOT/'alignment/v65/csa_attention_endpoint_20000_verified.json').read_text())
    assert proof['status']=='completed' and proof['all340_parameters_optimizer_RNG_nextupdate_verified'] and proof['native_sampler_label_free']
    cases=source['fixed_cases'];assert len(cases)==140
    matched=json.loads((ROOT/'alignment/v56/evaluation_plan.json').read_text())
    fields=['case_id','suite','spec','task_index','category']
    assert [{k:c[k] for k in fields} for c in cases]==[{k:c[k] for k in fields} for c in matched['cases']]
    for c in cases:assert (SHARED/'assets/cosmos_visual_alignment/v34_action_sensitive_alignment/canonical_starts'/f'{c["case_id"]}.json').exists()
    assert sha(proof['checkpoint'])==proof['checkpoint_sha256']
    original=json.loads((ROOT/'alignment/v67_arps/evaluation_plan.json').read_text());sources=dict(original['sources'])
    for name,h in source['sources'].items():
        if name in sources:assert sources[name]==h,name
        sources[name]=h
    for q in BASE.glob('*.py'):sources[str(q.relative_to(ROOT))]=sha(q)
    model=dict(checkpoint=proof['checkpoint'],sha256=proof['checkpoint_sha256'],step=20000,source='already completedv65; no retraining',training_job=proof['training_job'])
    p=dict(created_utc=now(),scope='complete prelockedv65 development evaluation; no new training',
        models={'csa_attention':model},cases=cases,source_training_plan_sha256=source['identity_sha256'],
        matched_control='v56 uniform_attention20k; same native warm architecture, initialization, LR, eligibility, Theia point/action/video objectives; only spatial attention target changes',
        matched_control_evaluation_plan_sha256=matched['identity_sha256'],matched_control_completion_sha256=sha(ROOT/'alignment/v56/evaluation_completion.json'),
        new_training_updates=0,max_new_development_rollouts=140,shards=7,cases_per_shard=20,
        roles='20clean/40light/40background/40sensor, previously exposed10/Long development subset, not fullPlus or unseenfinal',
        online_teacher=False,no_augmentation=True,post_training='clean LIBERO10 only',C0_prior='libero_all',
        new_asset_reservation_bytes=2000000000,shared_cap_bytes=400000000000,
        excluded_GPU_nodes=source['excluded_GPU_nodes'],sources=sources)
    p['identity_sha256']=digest(p);write(BASE/'evaluation_plan.json',p)
    print(json.dumps(dict(status='fixed',cases=140,sources=len(sources),checkpoint_sha256=model['sha256'],plan_sha256=p['identity_sha256'])),flush=True)


if __name__=='__main__':main()
