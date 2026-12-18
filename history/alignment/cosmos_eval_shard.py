"""Score one immutable case slice with the native renderer and action transport."""

import multiprocessing

from v3.evaluate import run_trial
from v33.common import write
from v33.evaluate import render_server
from v80_native7500_evaluation.evaluate import validate_result
from v114_dino_spatial_relation.closed_loop_gpu import stop_renderer


def score_cases(policy, cases, model, protocol, out, assets, budget, status, after_trial=None):
    suite=cases[0]['suite']
    assert all(c['suite']==suite for c in cases)
    ctx=multiprocessing.get_context('spawn')
    parent,child=ctx.Pipe()
    renderer=ctx.Process(target=render_server,args=(child,suite,str(out/'renderer'),policy.runtime.mode))
    renderer.start()
    child.close()
    status['phase']='scoring'
    write(out/'status.json',status)
    try:
        for case in cases:
            cid=case['case_id']
            dst=assets/'rollouts'/suite/cid
            assert not dst.exists()
            with budget.trial(cid):
                dst.mkdir(parents=True)
                source=dict(arm=model['arm'],case_id=cid,checkpoint_step=model['step'],checkpoint_sha256=model['sha256'],
                            eval_plan_sha256=status['eval_plan_sha256'],protocol_sha256=protocol['identity_sha256'],GPU_job=status['job'])
                write(dst/'trial_contract.json',dict(source,spec=case['spec'],started_job_id=status['job']))
                policy.dest,policy.case_id=dst,cid
                offset=len(policy.latencies)
                result=run_trial(policy,renderer,parent,case['spec'],dst)
                validate_result(dst,result,case,model,protocol)
                if after_trial is not None:
                    after_trial(dst,result)
                write(dst/'metadata.json',dict(result,**source,task_index=case['task_index'],category=case['category'],suite=suite))
                write(dst/'policy_timing.json',dict(seconds=policy.latencies[offset:],online_teacher=False))
            status['results'].append(dict(case_id=cid,steps=result['steps'],success=result['success']))
            write(out/'status.json',status)
            print('SCORED',model['arm'],cid,result['success'],result['steps'],flush=True)
    finally:
        stop_renderer(renderer,parent)
