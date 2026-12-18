"""Restore and score the clean-selected video-only recipe on the original simulator."""

from argparse import ArgumentParser
import multiprocessing
import os
import random
import traceback

import numpy as np
import torch

from v3.evaluate import run_trial
from v33.common import allocation, now, write
from v33.evaluate import render_server, array_hash
from v34.evaluate_repair import install as patch_ipc_preflight
from v34.evaluation_claim import claim
from v67_arps.utils import fingerprint
from v80_native7500_evaluation.evaluate import validate_result
from v94_parallel_predictive_evaluation.reset_probe import run as reset_probe
from v110_key_selected_evaluation.policy import Policy
from v112_fresh_head_evaluation.budget import Budget
from v114_dino_spatial_relation.closed_loop_gpu import stop_renderer
from v121_adapter_interpolation.evaluate_gpu import fixture_current
from v121_adapter_interpolation.evaluation import ARM_LIMIT, CASE_LIMIT, cases_for_shard

from .direct import ARM, EVAL, FAMILY, OUTPUT, checked, read, trial_dir
from .screen_gpu import VIDEO, Runtime, construct, install, parameters, source_plan, state_sha


CLAIM_KEY = 'effective_video'


def deploy(out, m):
    p = source_plan()
    endpoints = {k:r['checkpoint'] for k,r in p['endpoints'].items()}
    recipe = m['recipe']
    assert {k:r['sha256'] for k,r in endpoints.items()}==recipe['endpoints']
    torch.set_num_threads(1)
    old,x = parameters(endpoints['native'],5000)
    new,y = parameters(endpoints['spatial'],5000)
    assert x==y and x['split']=='train'
    values = construct(old,new,ARM,recipe['alpha'])
    assert all(torch.equal(values[n],t) for n,t in old.items() if not n.startswith(VIDEO))
    assert state_sha(values)==recipe['factors_sha256']
    torch.set_num_threads(8)
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    rt = Runtime(out/'runtime','spatial',inference=True)
    assert fingerprint(rt.model)==p['initial_trainable_sha256'] and rt.teacher is None
    rt.model.eval().requires_grad_(False)
    install(rt,old,old,0)
    native_replay = {cid:array_hash(rt.predict_action(fixture_current(r),r['video_seed']))==r['expected_action_sha256']
                     for cid,r in m['fixtures'].items()}
    write(out/'native_replay.json',dict(native_replay=native_replay, scored_trials=0))
    assert len(native_replay)==4 and all(native_replay.values())
    install(rt,values,values,0)
    head = rt.model.action_model
    lengths, positions = [], []

    def capture(_,args,kwargs):
        q = args[0] if args else kwargs['hidden_states']
        lengths.append((q.shape[1], *kwargs['encoder_hidden_states'].shape[1:]))

    hooks = [head.native.model.transformer_blocks[2*k].attn1.register_forward_pre_hook(capture,with_kwargs=True)
             for k in range(8)]
    hooks.append(head.native.position_embedding.register_forward_pre_hook(
        lambda _,args: positions.append(args[0].detach().cpu().tolist())))
    sample = m['fixtures']['clean_t00_i07']
    current = fixture_current(sample)
    try:
        before = rt.predict_action(current,sample['video_seed'])
        assert lengths==[(9,784,2048)]*32 and head.routing_trace==list(range(8))*4
        assert positions and all(x==list(range(8)) for x in positions)
    finally:
        for h in hooks:
            h.remove()
    assert before.shape==(8,7) and np.isfinite(before).all()
    assert np.array_equal(before,rt.predict_action(current,sample['video_seed']))
    with torch.no_grad():
        _, mapping = rt.action_conditioning_pass(current,sample['video_seed'])
    assert not mapping['GT_future_in_condition'] and mapping['camera_order']==['external','wrist']
    proof = dict(factors_sha256=recipe['factors_sha256'],teacher_absent=True,actual_readers=len(lengths),
                 native_replay=native_replay, true_future_in_input=False, action_positions=positions)
    write(out/'deployment.json',proof)
    return rt,proof


def score(rt, policy, m, protocol, cases, budget, status, out):
    suite = cases[0]['suite']
    ctx = multiprocessing.get_context('spawn')
    parent,child = ctx.Pipe()
    renderer = ctx.Process(target=render_server,args=(child,suite,str(out/'renderer'),rt.mode))
    renderer.start()
    child.close()
    model = dict(arm=ARM,step=5000,sha256=m['recipe_sha256'])
    try:
        for case in cases:
            cid = case['case_id']
            dst = trial_dir(case)
            assert not dst.exists(), ('Retain all earlier attempts',cid)
            with budget.trial(cid):
                dst.mkdir(parents=True)
                provenance = dict(arm=ARM,case_id=cid,family=FAMILY,checkpoint_step=5000,
                    checkpoint_sha256=m['recipe_sha256'],checkpoint_identity_kind='effective_weight_merge_recipe',
                    factors_sha256=m['recipe']['factors_sha256'],manifest_sha256=m['identity_sha256'],
                    protocol_sha256=m['protocol_sha256'],GPU_job=status['job'])
                write(dst/'trial_contract.json',dict(provenance,spec=case['spec'],started_job_id=status['job']))
                policy.dest,policy.case_id = dst,cid
                offset = len(policy.latencies)
                result = run_trial(policy,renderer,parent,case['spec'],dst)
                validate_result(dst,result,case,model,protocol)
                write(dst/'metadata.json',dict(result,**provenance,task_index=case['task_index'],
                      category=case['category'],suite=suite))
                write(dst/'policy_timing.json',dict(seconds=policy.latencies[offset:],online_teacher=False))
            status['results'].append(dict(case_id=cid,success=result['success'],steps=result['steps']))
            write(out/'status.json',status)
            print('SCORED',cid,result['success'],result['steps'],flush=True)
    finally:
        stop_renderer(renderer,parent)


def run(shard):
    device = allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    m,protocol = checked()
    cases = cases_for_shard(protocol,shard)
    if shard:
        assert read(EVAL/'verified_shard0.json')['manifest_sha256']==m['identity_sha256']
    job = os.environ['SLURM_JOB_ID']
    with claim(EVAL,CLAIM_KEY,shard):
        out = EVAL/f'shard{shard}'/f'GPU_{job}'
        out.mkdir(parents=True)
        s = dict(status='running',job=job,shard=shard,node=device['NodeList'],phase='renderer',
                 manifest_sha256=m['identity_sha256'],results=[])
        write(out/'status.json',s)
        try:
            s['renderer'] = reset_probe(out/'reset',protocol)
            s['phase'] = 'deploy'
            rt,s['deployment'] = deploy(out,m)
            policy = Policy(rt,ARM)
            patch_ipc_preflight()
            from isolated_render import test_ipc_equivalence
            (out/'IPC').mkdir()
            s['IPC'] = test_ipc_equivalence(policy,out/'IPC')
            policy.latencies.clear()
            policy.reset()
            assert not policy.calls and not rt.reference_cache
            OUTPUT.mkdir(parents=True,exist_ok=True)
            budget = Budget(EVAL,OUTPUT,limit=ARM_LIMIT,per_case=CASE_LIMIT,max_active=1)
            s['phase']='scoring'
            write(out/'status.json',s)
            score(rt,policy,m,protocol,cases,budget,s,out)
            assert len(s['results'])==20
            s.update(status='completed',peak_GPU_bytes=torch.cuda.max_memory_allocated())
        except BaseException:
            s.update(status='infrastructure_error',error=traceback.format_exc(),no_outcome_imputed=True)
            raise
        finally:
            write(out/'status.json',dict(s,finished_utc=now()))


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('shard',type=int,choices=range(7))
    run(parser.parse_args().shard)
