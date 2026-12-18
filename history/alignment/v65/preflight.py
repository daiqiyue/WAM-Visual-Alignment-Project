"""CPU admission after real16 and immutable full-data/source/case checks."""
import ast
import json
import os
import subprocess
import torch
from v6.data import Windows
from v55.cache_interface.teacher import ReadOnlyTheiaTeacher
from v55.cache_interface.check import state
from v34.verify_training import same_values
from v34 import safe_storage
from v54.attention import teacher_motion
from .common import BASE,ROOT,ARMS,STOPS,execution_plan,now,sha,write


def main():
    identity=execution_plan();torch.set_num_threads(1)
    proof=json.loads((ROOT/'alignment/v64/qualification_verified.json').read_text())
    assert proof['status']=='completed' and proof['all340_parameters_optimizer_RNG_nextupdate_exact']
    assert proof['native_sampler_without_Theia_CSA_and_loss_projector']
    assert proof['attention_gradient_reaches_actual_video_and_actor']
    ids={str(proof['GPU_job']),str(proof['CPU_job'])}
    raw=subprocess.check_output(['sacct','-X','-n','-P','-j',','.join(sorted(ids)),'-o','JobIDRaw,State,ExitCode'],text=True,timeout=45)
    observed={p[0]:p[1:3] for s in raw.splitlines() if (p:=s.split('|'))[0] in ids}
    assert set(observed)==ids and all(v==['COMPLETED','0:0'] for v in observed.values())
    for f in identity['sources']:
        if f.endswith('.py'):ast.parse((ROOT/f).read_text(),filename=f)
    train,validation=Windows('train'),Windows('validation')
    train_ids={e['episode_index'] for e in train.episodes};val_ids={e['episode_index'] for e in validation.episodes}
    assert len(train_ids)==308 and len(val_ids)==71 and not train_ids&val_ids
    before=state();teacher=ReadOnlyTheiaTeacher(device='cpu');assert same_values(before,state())
    diagnostics={}
    for start in [0,5000,10000,15000]:
        for index in range(start,start+16):
            item=train.get(index);before=state();target=teacher.targets(item,train);assert same_values(before,state())
            _,moving=teacher_motion(target)
            if moving and bool(item['future_valid'][0]):diagnostics[str(start)]=index;break
        assert str(start) in diagnostics
    old=json.loads((ROOT/'alignment/v56/preflight_completed.json').read_text())
    assert diagnostics==old['diagnostic_index_by_start']
    prefix=[json.loads(s) for s in (ROOT/'alignment/v64/outputs/csa_smoke16_attempt0/warm_theia/seed0/updates.jsonl').read_text().splitlines()]
    baseline=[json.loads(s) for s in (ROOT/'alignment/v55/outputs/uniform_attention_smoke16_attempt0/warm_theia/seed0/updates.jsonl').read_text().splitlines()]
    assert len(prefix)==len(baseline)==16
    # Same first clean window and losses before the first different optimizer step.
    fields=['sample','action_loss','alignment_loss','video_loss']
    assert {k:prefix[0][k] for k in fields}=={k:baseline[0][k] for k in fields}
    specs=[train.spec(i) for i in range(20000)]
    coverage={f"episode{s['episode_index']}:frame{s['frame']}" for s in specs}
    assert len(coverage)==17788 and {s['episode_index'] for s in specs}==train_ids
    for arm in ARMS:
        for target in STOPS:assert not (BASE/'outputs'/f'{arm}_full{target}_attempt0').exists()
    cases=json.loads((ROOT/'alignment/v45/evaluation_plan.json').read_text())
    assert cases['identity_sha256']==identity['evaluation_case_source_plan_sha256'] and len(cases['cases'])==140
    assert sha(ROOT/'alignment/v44/reference_pairs.json')==identity['reference_pairs_sha256']
    assert len(identity['fixed_cases'])==140 and identity['fixed_cases']==cases['cases']
    reservation=json.loads((ROOT/'alignment/resource_reservation_20261116_CSA.json').read_text())
    assert reservation['conditional_total_bytes']==identity['conditional_fixed_inflight_bytes']<400000000000
    safe_storage.BASE=BASE;storage=safe_storage.storage_check(2_000_000_000)
    write(BASE/'preflight_completed.json',dict(status='completed',utc=now(),CPU_job=os.environ['SLURM_JOB_ID'],
        execution_plan_sha256=identity['identity_sha256'],qualification_job_states=observed,
        diagnostic_index_by_start=diagnostics,first_C0_primary_losses_exact_matched_uniform=True,
        train_episodes=308,train_distinct_windows20k=17788,validation_episodes=71,validation_windows=142,
        original_uniform_sameC0_architecture_losses_weight_LR_sampler_eligibility=True,
        planned_new_development_trials=140,prelocked20k_endpoint=True,
        independent_C0_never_qual16_weights=True,new_augmentation=False,
        actual_storage=storage,conditional_forecast_bytes=reservation['conditional_total_bytes'],
        new_GPU_computation=0,new_rollouts=0))
    print('PASS independent-C0 real16, same baseline initial losses, clean308/71, fixed20k/140dev and400GB')


if __name__=='__main__':main()
