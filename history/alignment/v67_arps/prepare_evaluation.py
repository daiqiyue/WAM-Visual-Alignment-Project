"""Bind the previously fixed140 development cases to the three locked20k endpoints."""
import json
from .common import BASE,ARMS,ROOT,plan,digest,now,sha,write

def main():
    identity=plan();pipeline=json.loads((BASE/'pipeline_execution_plan.json').read_text())
    assert not (BASE/'evaluation_plan.json').exists()
    models={};sources=dict(pipeline['sources'])
    for arm in ARMS:
        proof=BASE/f'{arm}_20000_verified.json';result=json.loads(proof.read_text())
        assert result['status']=='completed' and result['all_parameters_optimizer_RNG_exact']
        assert sha(result['checkpoint'])==result['checkpoint_sha256']
        models[arm]=dict(checkpoint=result['checkpoint'],sha256=result['checkpoint_sha256'],step=20000)
        sources[str(proof.relative_to(ROOT))]=sha(proof)
    value=dict(created_utc=now(),cases=identity['fixed_cases'],models=models,sources=sources,
        experiment_plan_sha256=identity['identity_sha256'],max_new_rollouts=420,
        scope=identity['evaluation_scope'],selection='three prelocked20k endpoints, all140samecases/model; no success-based selection',
        teacher_or_GT_future_in_policy_input=False,innovation_weight=0)
    value['identity_sha256']=digest(value);write(BASE/'evaluation_plan.json',value)
if __name__=='__main__':main()
