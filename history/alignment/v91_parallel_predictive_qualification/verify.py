"""Verify all three bounded training qualifications; never submit more training."""
import json
import os
from pathlib import Path
import hashlib

BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for c in iter(lambda:f.read(8<<20),b''):h.update(c)
    return h.hexdigest()


def main():
    p=json.loads((BASE/'plan.json').read_text())
    for f,h in p['sources'].items():assert sha(ROOT/f)==h,f
    rows=[]
    for arm in ['none','current','future']:
        receipt=json.loads((BASE/(arm+'_completed.json')).read_text())
        assert sha(receipt['result'])==receipt['sha256']
        r=json.loads(Path(receipt['result']).read_text())
        assert r['status']=='completed_bounded16_full_policy_qualification' and r['arm']==arm
        assert r['plan_sha256']==p['identity_sha256']
        assert r['retained_updates']==16 and r['total_optimizer_step_calls']==18
        assert r['parameters_optimizer_RNG_nextupdate_exact']
        assert r['teacher_and_loss_head_removed_physical_actions_exact']
        assert r['reset_counter_cache_RNG_replay_exact']
        assert r['nonzero_optimizer_parameter_states']>0 and r['new_rollouts']==0
        checkpoint=Path(r['checkpoint']['path'])
        assert checkpoint.stat().st_size==r['checkpoint']['bytes']
        assert sha(checkpoint)==r['checkpoint']['sha256']
        rows.append(r)
    assert len({r['common_initial_trainables_sha256'] for r in rows})==1
    output=dict(status='completed_all3_bounded16_GPU_CPU_verified',CPU_job=os.environ.get('SLURM_JOB_ID'),
        plan_sha256=p['identity_sha256'],retained_updates=48,total_optimizer_step_calls=54,
        common_initialization_exact=True,results=rows,
        actual_post16_action_to_state_gradient_positive_all=all(r['actual_post16_action_to_states_gradient']>0 for r in rows),
        new_rollouts=0,automatic_main_training_admitted=False,cold_reconstruction_tested=False)
    (BASE/'completed.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps({k:output[k] for k in ['status','retained_updates','new_rollouts','actual_post16_action_to_state_gradient_positive_all']}),flush=True)


if __name__=='__main__':main()
