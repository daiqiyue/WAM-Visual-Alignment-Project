"""CPU-only source, split, label-readout indexing and storage checks."""
import ast
import json
import os
from .common import BASE, ROOT, digest, now, sha, write
from .main_train import execution_plan, location
from v6.data import Windows
from v34 import safe_storage


def main():
    identity = execution_plan()
    train, validation = Windows('train'), Windows('validation')
    train_ids = {r['episode_index'] for r in train.episodes}
    val_ids = {r['episode_index'] for r in validation.episodes}
    assert len(train_ids) == 308 and len(val_ids) == 71 and not train_ids & val_ids
    assert identity['training']['updates'] == 20000
    for target in [5000,10000,15000,20000]:assert not location(target).exists()
    for name in identity['sources']:
        if name.startswith('alignment/v51/') and name.endswith('.py'):
            ast.parse((ROOT/name).read_text())
    tasks = [validation.spec(i)['task_index'] for i in range(142)]
    wrong = [next((i+offset)%len(tasks) for offset in range(1,len(tasks))
                  if tasks[(i+offset)%len(tasks)] != tasks[i]) for i in range(len(tasks))]
    assert len(wrong) == 142 and all(tasks[i] != tasks[j] for i,j in enumerate(wrong))
    proof = json.loads((ROOT/'alignment/v50/dinov3_smallfit512_verified.json').read_text())
    assert proof['status']=='completed' and proof['all340_parameters_optimizer_RNG_nextupdate_exact']
    assert proof['alignment_updates_action_read_video_LoRA'] and proof['native_sampler_exact_teacher_loss_only']
    decision = json.loads((ROOT/'alignment/v50/decision_after512.json').read_text())
    assert decision['status'].startswith('admit_prelocked_main_candidate_contingent_')
    assert decision['identity_sha256']==digest({k:v for k,v in decision.items() if k!='identity_sha256'})
    cases = identity['evaluation']['cases']
    assert len(cases)==len({c['case_id'] for c in cases})==140
    assert sum(c['suite']=='clean' for c in cases)==20
    reference = json.loads((ROOT/identity['evaluation']['reference_source']).read_text())
    assert reference['reference_rows']==280
    assert reference['identity_sha256']==digest({k:v for k,v in reference.items() if k!='identity_sha256'})
    for arm in ['baseline','patch']:
        assert set(reference['references'][arm])=={c['case_id'] for c in cases}
        for row in reference['references'][arm].values():assert sha(row['metadata'])==row['metadata_sha256']
    specs = [train.spec(i) for i in range(20000)]
    assert {s['episode_index'] for s in specs}==train_ids and len({s['task_index'] for s in specs})==10
    safe_storage.BASE=BASE
    capacity=safe_storage.storage_check(identity['new_branch_storage_bound_bytes'])
    write(BASE/'main_preflight_completed.json',dict(status='completed',utc=now(),CPU_job=os.environ['SLURM_JOB_ID'],
        execution_plan_sha256=identity['identity_sha256'],train_episodes=308,validation_episodes=71,
        planned20000_distinct_windows=len({(s['episode_index'],s['frame']) for s in specs}),
        heldout_wrong_task_indices=wrong,all142_readout_wrong_labels_task_distinct=True,
        fixed_dev_cases=140,reused_control_records_bound=280,no_Plus_training=True,storage_actual=capacity,
        no_qualification_parameter_inheritance=True,new_training_updates=0,new_rollouts=0))


if __name__=='__main__':main()
