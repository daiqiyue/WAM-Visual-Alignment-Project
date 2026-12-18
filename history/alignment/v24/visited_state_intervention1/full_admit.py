"""Strict40-case conditional-development summary; never joins the formal policy table."""
import csv
import datetime
import os
import subprocess
from pathlib import Path
import numpy as np
from .common import HERE,gate,read,sha,write_new


def main():
    import torch
    from v20.retry1.state_audit import exact
    from v21.training_common import completed
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    plan=gate();smoke=read(HERE/'evidence/CPU_smoke_admission.json');assert smoke['passed']
    expansion=read(HERE/'evidence/expansion_submission.json')
    jobs=list(read(HERE/'evidence/smoke_submission.json')['GPU_jobs'].values())+list(expansion['GPU_jobs'].values())
    for job in jobs:completed(job)
    rows=[];pairs=[];totals=[]
    for model in plan['models']:
        setting=model['setting'];group=[]
        for case in sorted([c for c in plan['cases'] if c['setting']==setting],key=lambda c:c['task_index']):
            index=case['task_index'];folder=HERE/'outputs'/setting/f'task{index:02d}'
            proof=read(folder/'completed.json')
            assert proof['passed'] and proof['plan_sha256']==plan['identity_sha256']
            assert proof['checkpoint_sha256']==model['sha256'] and proof['all336_loaded_parameters_and_all_versions_unchanged']
            starts=[];rngs=[];outcomes={}
            for condition in plan['conditions']:
                directory=folder/condition;r=read(directory/'result.json')
                assert r['state']=='completed_conditional_development_rollout'
                assert r['historical_initial_physics_and_all_inputs_exact'] and r['physical_model_checks']==78
                assert r['absolute_counter_at_branch']==16 and r['source_unchanged_by_probe'] and r['training_updates']==0
                assert sha(directory/'branch_start.npz')==r['branch_start_sha256']
                assert sha(directory/'arrays.npz')==r['arrays_sha256']
                with np.load(directory/'branch_start.npz',allow_pickle=False) as data:starts.append({k:data[k].copy() for k in data.files})
                rngs.append(torch.load(directory/'branch_start_RNG.pt',map_location='cpu',weights_only=False))
                if condition=='native':
                    assert r['all_historical_raw_suffix_chunks_and_all_executed_commands_exact']
                    with np.load(directory/'arrays.npz',allow_pickle=False) as data:
                        assert np.array_equal(data['actions'],np.load(Path(case['source_directory'])/'actions.npy',allow_pickle=False))
                row=dict(setting=setting,task_index=index,case_id=case['case_id'],condition=condition,
                    success=int(r['success']),absolute_steps=r['absolute_steps'],prefix_steps=128,
                    termination_reason=r['termination_reason'],checkpoint_sha256=model['sha256'],
                    plan_sha256=plan['identity_sha256'],GPU_job=r['GPU_job'],source=str((directory/'result.json').resolve()),
                    source_sha256=sha(directory/'result.json'),role='conditional old-development diagnostic, not formal policy success rate')
                rows.append(row);outcomes[condition]=row
            assert starts[0]['prefix_states'].shape[0]==129
            assert all(np.array_equal(starts[0][k],starts[1][k]) for k in starts[0])
            assert exact(rngs[0],rngs[1])
            a,b=outcomes['native'],outcomes['canonical_current']
            pair=dict(setting=setting,task_index=index,case_id=case['case_id'],native_success=a['success'],
                      canonical_success=b['success'],canonical_only=int(not a['success'] and b['success']),
                      native_only=int(a['success'] and not b['success']),native_steps=a['absolute_steps'],
                      canonical_steps=b['absolute_steps'])
            pairs.append(pair);group.append(pair)
        totals.append(dict(setting=setting,cases=len(group),native_successes=sum(p['native_success'] for p in group),
                           canonical_successes=sum(p['canonical_success'] for p in group),
                           canonical_only=sum(p['canonical_only'] for p in group),native_only=sum(p['native_only'] for p in group)))
    assert len(rows)==40 and len(pairs)==20
    for name,data in [('conditional_by_case.csv',rows),('conditional_paired.csv',pairs),('conditional_totals.csv',totals)]:
        with (HERE/'evidence'/name).open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    raw=subprocess.check_output(['sacct','-j',','.join(jobs),'-n','-P','--format=JobIDRaw,State,ElapsedRaw,ExitCode'],text=True)
    cost=[]
    for line in raw.splitlines():
        r=line.split('|')
        if r[0] in jobs:
            assert r[1]=='COMPLETED' and r[3]=='0:0';cost.append(dict(job=r[0],GPU_seconds=int(r[2])))
    assert len(cost)==8
    value=dict(passed=True,state='completed40_conditional_development_rollouts',CPU_job=os.environ['SLURM_JOB_ID'],
        checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),plan_sha256=plan['identity_sha256'],
        totals=totals,new_conditional_rollouts=40,old_formal_rollouts_added=0,training_updates=0,
        all20_native_full_command_and_raw_suffix_parity=True,all20_paired129_state_prefix_and_start_RNG_exact=True,
        actual_GPU_allocations=cost,allocated_GPU_seconds=sum(c['GPU_seconds'] for c in cost),
        prior_render_qualification_GPU_seconds_including_all_failures=396,
        goal_achieved=False,formal_or_reserved=False,new_deployable_method=False,
        limitation='Only10 exposed background cases per model; branches start from each model own old visited state128. Models can have different physical branch states, so cross-model recovery differences are not a causal alignment effect. Canonical images use privileged current simulator data. No unseen/final benchmark inference; later trajectories naturally diverge.')
    write_new(HERE/'evidence/CPU_full_admission.json',value);print(value)


if __name__=='__main__':main()
