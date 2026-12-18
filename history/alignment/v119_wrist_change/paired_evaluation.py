"""Direct, fixed-case LIBERO / LIBERO-Plus evaluation at the same fit step."""
from argparse import ArgumentParser
from pathlib import Path
import multiprocessing
import os
import random
import traceback

from v33.common import ROOT, SHARED, allocation, digest, now, sha, write
from v110_key_selected_evaluation.common import checked_plan as native_evaluation
from v111_scratch_multilayer_head.common import storage_snapshot_lock
from v112_fresh_head_evaluation.budget import used_bytes
from v117_wrist_spatial import production as uniform

from .pair_inputs import CASE_LOCK, checked_cases, inspect
from .production import BASE, checked_plan, reserve


ARMS = ('uniform_wrist', 'change_weighted_wrist')
STEPS = (5000, 20000)
EVAL = BASE/'paired_eval'
OUTPUT = SHARED/'assets/cosmos_visual_alignment/v119_paired_wrist_eval'
FAMILY = 'v119_same_update_wrist_comparison'
ARM_LIMIT = 650_000_000
CASE_LIMIT = 64_000_000
CAP = 400_000_000_000


def endpoint(step):
    assert step in STEPS
    return EVAL/f'{step:05d}'


def asset_arm(step, arm):
    assert arm in ARMS
    return OUTPUT/f'{step:05d}'/arm


def cases_for_shard(protocol, shard):
    assert 0 <= shard < 7
    cases = protocol['cases'][20*shard:20*(shard+1)]
    assert len(cases)==20 and len({r['case_id'] for r in cases})==20
    assert {row['suite'] for row in cases} == ({'plus'} if shard else {'clean'})
    return cases


def capacity():
    with storage_snapshot_lock():
        base_snapshot = reserve(checked_plan())
        planned = sum(max(0, ARM_LIMIT-used_bytes(asset_arm(step, arm))) for step in STEPS for arm in ARMS)
        projected = base_snapshot['used_bytes']+base_snapshot['anticipated_bytes']+planned
        result = dict(utc=now(), base=base_snapshot, remaining_eval_bytes=planned,
                      projected_bytes=projected, cap_bytes=CAP, passed=projected <= CAP)
        write(EVAL/'last_capacity.json', result)
    assert result['passed'], result
    return result


def admit(step, inputs):
    assert inputs['step']==step and not inputs['missing'] and tuple(inputs['files'])==ARMS
    lock, protocol = checked_cases()
    assert inputs['protocol_sha256']==protocol['identity_sha256']
    files = ('paired_evaluation.py', 'pair_inputs.py', 'paired_audit.py', 'dispatch_paired.py', 'PAIRED_GPU.sbatch')
    sources = {str((BASE/name).relative_to(ROOT)): sha(BASE/name) for name in files}
    for name in ('alignment/v110_key_selected_evaluation/policy.py', 'alignment/v3/evaluate.py',
                 'alignment/v33/evaluate.py', 'alignment/v94_parallel_predictive_evaluation/reset_probe.py'):
        sources[name] = sha(ROOT/name)
    manifest = dict(family=FAMILY, step=step, case_lock_sha256=sha(CASE_LOCK),
                    protocol_sha256=protocol['identity_sha256'], case_ids=lock['case_ids'],
                    models=inputs['files'], capacity=capacity(), sources=sources)
    manifest['identity_sha256'] = digest(manifest)
    path = endpoint(step)/'manifest.json'
    assert not path.exists()
    write(path, manifest)
    return manifest


def checked(step):
    m = uniform.read(endpoint(step)/'manifest.json')
    assert m['identity_sha256']==digest({k:v for k,v in m.items() if k!='identity_sha256'})
    assert m['capacity']['passed'] and m['step']==step and m['family']==FAMILY
    assert m['case_lock_sha256']==sha(CASE_LOCK)
    assert all(sha(ROOT/name)==value for name,value in m['sources'].items())
    lock, protocol = checked_cases()
    assert m['case_ids']==lock['case_ids'] and m['protocol_sha256']==protocol['identity_sha256']
    return m, protocol


def restore(out, step, arm, receipt):
    import numpy as np
    import torch
    from wrappers.models import CurrentObservation
    from v92_checkpoint_io.checkpoint import load
    from v117_wrist_spatial.runtime import Runtime as Uniform
    from .runtime import Runtime as Weighted

    if arm == 'uniform_wrist':
        runtime_class, plan = Uniform, uniform.checked_plan()
    else:
        assert arm == 'change_weighted_wrist'
        runtime_class, plan = Weighted, checked_plan()
    assert receipt['training_plan_sha256']==plan['identity_sha256']
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    runtime = runtime_class(out, inference=True)
    cp = receipt['checkpoint']
    contents = load(cp, runtime, plan, opt=None)
    assert contents['step']==step and len(contents['parameters'])==336 and runtime.teacher is None
    params = dict(runtime.model.named_parameters())
    assert all(torch.equal(params[name].detach().cpu(), v) for name,v in contents['parameters'].items())
    del contents
    native, _ = native_evaluation()
    fixture = native['preflight_current_input']
    assert sha(fixture['path'])==fixture['sha256']
    with np.load(fixture['path'], allow_pickle=False) as d:
        current = CurrentObservation(d['image'], d['wrist_image'], d['proprio'], str(d['instruction'].item()))
    head = runtime.model.action_model
    sizes, positions = [], []

    def see(_, args, kwargs):
        query = args[0] if args else kwargs['hidden_states']
        shape = (query.shape[1], *kwargs['encoder_hidden_states'].shape[1:])
        sizes.append(shape)

    hooks = [head.native.model.transformer_blocks[2*i].attn1.register_forward_pre_hook(see, with_kwargs=True)
             for i in range(8)]
    hooks.append(head.native.position_embedding.register_forward_pre_hook(
        lambda _, args: positions.append(args[0].detach().cpu().tolist())))
    try:
        before = runtime.predict_action(current, 7)
        assert sizes==[(9,784,2048)]*32 and head.routing_trace==list(range(8))*4
        assert positions and all(row==list(range(8)) for row in positions)
    finally:
        for hook in hooks:
            hook.remove()
    runtime.model.eval().requires_grad_(False)
    after = runtime.predict_action(current, 7)
    assert before.shape==(8,7) and np.isfinite(after).all() and np.array_equal(before, after)
    with torch.no_grad():
        _, mapping = runtime.action_conditioning_pass(current, 7)
    assert not mapping['GT_future_in_condition'] and mapping['camera_order']==['external','wrist']
    model = dict(arm=arm, step=step, sha256=cp['sha256'])
    proof = dict(status='exact_native_checkpoint_deployed', model=model, teacher_absent=True,
                 future_target_absent=True, frozen_actions_exact=True, native_readers=32,
                 actual_action_positions=positions)
    write(out/'inference_contract.json', proof)
    return runtime, model, proof


def run(step, arm, shard):
    import torch
    from v3.evaluate import run_trial
    from v33.evaluate import render_server
    from v34.evaluate_repair import install
    from v34.evaluation_claim import claim
    from v80_native7500_evaluation.evaluate import validate_result
    from v94_parallel_predictive_evaluation.reset_probe import run as reset_probe
    from v110_key_selected_evaluation.policy import Policy
    from v112_fresh_head_evaluation.budget import Budget
    from v114_dino_spatial_relation.closed_loop_gpu import stop_renderer

    allocation()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    m, protocol = checked(step)
    cases = cases_for_shard(protocol, shard)
    cp = m['models'][arm]['checkpoint']
    if shard:
        gate = uniform.read(endpoint(step)/arm/'verified_shard0.json')
        assert gate['status']=='verified_fixed_shard' and gate['manifest_sha256']==m['identity_sha256']
        assert gate['checkpoint_sha256']==cp['sha256'] and len(gate['rows'])==20
    local = endpoint(step)/arm
    assets = asset_arm(step, arm)
    assets.mkdir(parents=True, exist_ok=True)
    budget = Budget(local, assets, limit=ARM_LIMIT, per_case=CASE_LIMIT, max_active=1)
    job = os.environ['SLURM_JOB_ID']
    with claim(endpoint(step), arm, shard):
        out = local/f'shard{shard}'/f'GPU_{job}'
        out.mkdir(parents=True, exist_ok=False)
        status_path = out/'status.json'
        status = dict(status='running', family=FAMILY, arm=arm, checkpoint_sha256=cp['sha256'],
                      manifest_sha256=m['identity_sha256'], GPU_job=job, results=[], shard=shard,
                      phase='renderer_preflight')
        write(status_path, status)
        try:
            status['renderer_probe'] = reset_probe(out/'reset', protocol)
            status['phase'] = 'checkpoint_preflight'
            runtime, model, status['inference_contract'] = restore(out, step, arm, m['models'][arm])
            policy = Policy(runtime, arm)
            install()
            from isolated_render import test_ipc_equivalence
            (out/'IPC').mkdir()
            status['IPC'] = test_ipc_equivalence(policy, out/'IPC')
            policy.latencies.clear()
            policy.reset()
            assert policy.calls==0 and not runtime.reference_cache
            status['phase'] = 'scoring'
            write(status_path, status)
            suite = cases[0]['suite']
            context = multiprocessing.get_context('spawn')
            parent, child = context.Pipe()
            renderer = context.Process(target=render_server, args=(child,suite,str(out/'renderer'),runtime.mode))
            renderer.start()
            child.close()
            try:
                for case in cases:
                    key = case['case_id']
                    dest = assets/'rollouts'/suite/key
                    assert not dest.exists(), f'Existing case must be audited before retry: {dest}'
                    with budget.trial(key):
                        dest.mkdir(parents=True)
                        source = dict(case_id=key, arm=arm, family=FAMILY, checkpoint_step=step,
                            checkpoint_sha256=cp['sha256'], protocol_sha256=protocol['identity_sha256'],
                            manifest_sha256=m['identity_sha256'])
                        write(dest/'trial_contract.json', dict(source, started_job_id=job, spec=case['spec']))
                        policy.dest, policy.case_id = dest, key
                        start = len(policy.latencies)
                        result = run_trial(policy, renderer, parent, case['spec'], dest)
                        validate_result(dest, result, case, model, protocol)
                        write(dest/'metadata.json', dict(result, **source, GPU_job=job,
                            task_index=case['task_index'], suite=suite, category=case['category']))
                        write(dest/'policy_timing.json', dict(seconds=policy.latencies[start:], online_teacher=False))
                    status['results'].append(dict(case_id=key, success=bool(result['success']), steps=result['steps']))
                    write(status_path, status)
            finally:
                stop_renderer(renderer, parent)
            status['status'] = 'completed'
        except BaseException:
            status.update(status='infrastructure_error', error=traceback.format_exc(), no_outcome_imputed=True)
            raise
        finally:
            write(status_path, dict(status, finished_utc=now()))


if __name__ == '__main__':
    a = ArgumentParser()
    a.add_argument('step', type=int, choices=STEPS)
    a.add_argument('arm', choices=ARMS)
    a.add_argument('shard', type=int, choices=range(7))
    args = a.parse_args()
    run(args.step, args.arm, args.shard)
