"""CPU-only audit of the locked case/source/job graph before enabling admission."""
import json
import os
import subprocess
from collections import Counter

from v33.common import ROOT, digest, now, sha, write

BASE = ROOT / 'alignment/v38'


def main():
    plan=json.loads((BASE/'continuation_plan.json').read_text())
    assert plan['identity_sha256']==digest({k:v for k,v in plan.items() if k!='identity_sha256'})
    for path,expected in plan['sources'].items():
        assert sha(ROOT/path)==expected,path
    candidate=json.loads((BASE/'closedloop_protocol.json').read_text())
    control=json.loads((ROOT/'alignment/v37/closedloop_protocol.json').read_text())
    for case_plan in [candidate,control]:
        assert case_plan['identity_sha256']==digest({k:v for k,v in case_plan.items() if k!='identity_sha256'})
        assert case_plan['case_list_sha256']==digest(case_plan['cases'])
    assert candidate['cases']==control['cases']
    cases=candidate['cases']
    assert len(cases)==40 and len({c['case_id'] for c in cases})==40
    categories=Counter(c['category'] for c in cases)
    assert set(categories.values())=={10} and len(categories)==4
    assert Counter(c['task_index'] for c in cases)=={t:4 for t in range(10)}
    assert all(c['spec']['policy_seed']==7 and c['spec']['init_state_id']==7 for c in cases)
    init=json.loads((BASE/'checkpoint_audit.json').read_text())['original_initialization']
    other=json.loads((ROOT/'alignment/v37/checkpoint_audit.json').read_text())['original_initialization']
    for key in ['initial_action_and_bridge_sha256','video_C0','action_parameters','video_layers_zero_based','memory_shape','time_groups','cameras','rgb_alignment_offsets']:
        assert init[key]==other[key],key
    probe=json.loads((BASE/'deployment_probe_result.json').read_text())
    assert probe['status']=='completed' and probe['IPC_equivalence']['passed']
    assert not probe['inference_contract']['alignment_projector_retained']
    assert probe['inference_contract']['label_teacher_absent']
    review=json.loads((BASE/'decision_after5000.json').read_text())
    assert review['status']=='agent_review_completed_continue_preplanned_matched20k'
    jobs=json.loads((BASE/'jobs.json').read_text())
    roles=['theia10000','verify10000','theia15000','verify15000','theia20000','verify20000','deployment_probe']
    ids={str(jobs[k]) for k in roles}
    raw=subprocess.check_output(['sacct','-j',','.join(sorted(ids)),'-n','-P','--format=JobIDRaw,State,ExitCode'],text=True,timeout=45)
    states={p[0]:dict(state=p[1],exit_code=p[2]) for line in raw.splitlines() if (p:=line.split('|'))[0] in ids}
    assert set(states)==ids
    assert all(s['state'] in ['PENDING','RUNNING','COMPLETED'] for s in states.values())
    assert not (BASE/'evaluation_plan.json').exists(),'No premature or duplicate evaluation admission'
    write(BASE/'continuation_preflight.json',dict(status='completed',utc=now(),CPU_job=os.environ['SLURM_JOB_ID'],
        plan_sha256=plan['identity_sha256'],sources_verified=len(plan['sources']),
        fixed_cases=40,categories=dict(categories),all_tasks=10,shared_case_digest=candidate['case_list_sha256'],
        common_initialization_and_native_interface_verified=True,actual_deployment_probe_verified=True,
        scheduler=states,no_premature_evaluation_plan=True,new_optimizer_updates=0,new_rollouts=0))
    print(json.dumps(dict(status='completed',cases=40,sources=len(plan['sources']),new_rollouts=0)),flush=True)


if __name__=='__main__':
    main()
