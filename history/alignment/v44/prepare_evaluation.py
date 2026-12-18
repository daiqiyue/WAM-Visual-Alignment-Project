"""Lock actual20k delta weights to all140 previously declared development cases."""
import json
from .common import BASE,now,plan,digest,sha,write
from .full_driver import execution_plan


def main():
    identity,execution=plan(),execution_plan()
    assert not (BASE/'evaluation_plan.json').exists()
    proof=json.loads((BASE/'endpoint_20000_verified.json').read_text())
    assert proof['status']=='completed' and proof['target']==20000 and proof['full_state_native_sampler_verified']
    assert sha(proof['checkpoint'])==proof['checkpoint_sha256']
    assert json.loads((BASE/'deployment_verified.json').read_text())['status']=='completed'
    reference=json.loads((BASE/'reference_pairs.json').read_text())
    assert reference['identity_sha256']==digest({k:v for k,v in reference.items() if k!='identity_sha256'})
    assert reference['reference_rows']==280
    cases=identity['planned_evaluation']['cases']
    value=dict(created_utc=now(),cases=cases,case_list_sha256=digest(cases),
        models=dict(delta=dict(checkpoint=proof['checkpoint'],sha256=proof['checkpoint_sha256'],step=20000,
            training='independent originalC0 warmTheiaH17 + one temporal-difference loss, cleanLIBERO10only')),
        sources=execution['sources'],training_plan_sha256=identity['identity_sha256'],execution_plan_sha256=execution['identity_sha256'],
        reference_pairs=reference['references'],reference_evidence_sha256=sha(BASE/'reference_pairs.json'),
        max_new_rollouts=140,reused_control_rollouts=280,shards=7,trials_per_shard=20,
        scope='one seed, exposed LIBERO10/Long visual development subset; not full or unseen benchmark',
        selection='fixed20k endpoint and all140 cases, no success-based retries or checkpoint/case selection',
        shared_storage_cap_bytes=400000000000,future_GT_in_action_inputs=False,
        interpretation='delta versus pureTheia is the matched extra-loss comparison; also report noalignment reference. Same warmnativehead/videoLoRA/readers/teacher/LR/data/budget; no claim of universal robustness from one exposed subset.')
    value['identity_sha256']=digest(value);write(BASE/'evaluation_plan.json',value)


if __name__=='__main__':main()
