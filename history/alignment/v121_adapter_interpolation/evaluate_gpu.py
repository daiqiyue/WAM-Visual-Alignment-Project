"""Execute one fixed shard with a reproduced native reference and frozen policy."""

from argparse import ArgumentParser
import multiprocessing
import os
from pathlib import Path
import random
import traceback

import numpy as np
import torch

from wrappers.models import CurrentObservation
from v3.evaluate import run_trial
from v33.common import allocation, now, sha, write
from v33.evaluate import array_hash, render_server
from v34.evaluate_repair import install as install_evaluator
from v34.evaluation_claim import claim
from v67_arps.utils import fingerprint
from v80_native7500_evaluation.evaluate import validate_result
from v94_parallel_predictive_evaluation.reset_probe import run as reset_probe
from v110_key_selected_evaluation.policy import Policy
from v112_fresh_head_evaluation.budget import Budget
from v114_dino_spatial_relation.closed_loop_gpu import stop_renderer

from .evaluation import ARM, ARM_LIMIT, CASE_LIMIT, EVAL, FAMILY, OUTPUT, cases_for_shard, checked, proof_path, read
from .screen import Runtime, checked as screen_plan, install, parameters


def fixture_current(fixture):
    path = Path(fixture['path'])
    assert sha(path) == fixture['sha256']
    with np.load(path, allow_pickle=False) as data:
        current = CurrentObservation(data['image'], data['wrist_image'], data['proprio'], str(data['instruction'].item()))
    expected = read(fixture['canonical'])
    assert array_hash(current.image) == expected['image_sha256']
    assert array_hash(current.wrist_image) == expected['wrist_sha256']
    assert array_hash(current.proprio) == expected['proprio_sha256'] and current.instruction == expected['instruction']
    return current


@torch.no_grad()
def restore(out, manifest):
    plan = screen_plan()
    recipes = manifest['recipe']
    reference_checkpoint = plan['endpoints']['native']['checkpoint']
    aligned_checkpoint = plan['endpoints']['spatial']['checkpoint']
    assert recipes['source_checkpoints'] == dict(native=reference_checkpoint['sha256'], spatial=aligned_checkpoint['sha256'])
    native, native_coverage = parameters(reference_checkpoint, 5000)
    aligned, aligned_coverage = parameters(aligned_checkpoint, 5000)
    assert native_coverage == aligned_coverage and native_coverage['split'] == 'train'
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    rt = Runtime(out/'runtime', 'spatial', inference=True)
    assert rt.teacher is None and fingerprint(rt.model) == plan['initial_trainable_sha256']
    rt.model.eval()
    install(rt,native,aligned,0)
    fixtures = manifest['fixtures']
    observed = {cid:array_hash(rt.predict_action(fixture_current(f),f['video_seed'])) for cid,f in fixtures.items()}
    parity = {cid:value == fixtures[cid]['expected_action_sha256'] for cid,value in observed.items()}
    write(out/'reference_parity.json', dict(reference_action_parity=parity, observed_sha256=observed,
          expected_sha256={cid:f['expected_action_sha256'] for cid,f in fixtures.items()}, scored_trials=0))
    assert all(parity.values()), 'Historical native reference first-action replay differs. Zero scored actions.'
    install(rt,native,aligned,recipes['alpha'])
    weights = fingerprint(rt.model)
    rt.model.requires_grad_(False)
    first = fixtures['clean_t00_i07']
    example = fixture_current(first)
    head = rt.model.action_model
    shapes, positions = [], []

    def record_shape(_, args, kwargs):
        query = args[0] if args else kwargs['hidden_states']
        shapes.append((query.shape[1], *kwargs['encoder_hidden_states'].shape[1:]))

    hooks = [head.native.model.transformer_blocks[2*i].attn1.register_forward_pre_hook(record_shape, with_kwargs=True)
             for i in range(8)]
    hooks.append(head.native.position_embedding.register_forward_pre_hook(
        lambda _, args: positions.append(args[0].detach().cpu().tolist())))
    try:
        output = rt.predict_action(example,first['video_seed'])
        assert shapes == [(9,784,2048)]*32 and head.routing_trace == list(range(8))*4
        assert positions and all(row == list(range(8)) for row in positions)
    finally:
        for hook in hooks:
            hook.remove()
    assert output.shape == (8,7) and np.isfinite(output).all()
    assert np.array_equal(output, rt.predict_action(example,first['video_seed']))
    _, mapping = rt.action_conditioning_pass(example,first['video_seed'])
    assert not mapping['GT_future_in_condition'] and mapping['camera_order'] == ['external','wrist']
    proof = dict(teacher_absent=True, future_targets_absent=True, alpha=recipes['alpha'],
                 interpolated_parameter_sha256=weights, reference_action_parity=parity,
                 actual_native_reader_count=len(shapes), action_positions=positions,
                 candidate_fixture_action_sha256=array_hash(output))
    write(out/'inference_contract.json',proof)
    return rt, proof


def score(rt, policy, out, cases, model, manifest, protocol, budget, status):
    suite = cases[0]['suite']
    context = multiprocessing.get_context('spawn')
    parent, child = context.Pipe()
    renderer = context.Process(target=render_server, args=(child,suite,str(out/'renderer'),rt.mode))
    renderer.start()
    child.close()
    try:
        for case in cases:
            key = case['case_id']
            dst = OUTPUT/'rollouts'/suite/key
            assert not dst.exists(), ('Retain any earlier case outcome or partial attempt', key)
            with budget.trial(key):
                dst.mkdir(parents=True)
                source = dict(case_id=key, arm=ARM, family=FAMILY, checkpoint_step=5000,
                              checkpoint_sha256=model['sha256'], protocol_sha256=protocol['identity_sha256'],
                              manifest_sha256=manifest['identity_sha256'], evaluation_identity_kind='interpolation_recipe',
                              interpolated_parameter_sha256=status['inference']['interpolated_parameter_sha256'])
                write(dst/'trial_contract.json',dict(source,spec=case['spec'],started_job_id=status['job']))
                policy.dest, policy.case_id = dst,key
                offset = len(policy.latencies)
                result = run_trial(policy,renderer,parent,case['spec'],dst)
                validate_result(dst,result,case,model,protocol)
                write(dst/'metadata.json',dict(result,**source,GPU_job=status['job'],suite=suite,
                      category=case['category'],task_index=case['task_index']))
                write(dst/'policy_timing.json',dict(seconds=policy.latencies[offset:],online_teacher=False))
            status['results'].append(dict(case_id=key,success=result['success'],steps=result['steps']))
            write(out/'status.json',status)
            print('SCORED',key,result['success'],result['steps'],flush=True)
    finally:
        stop_renderer(renderer,parent)


def run(shard):
    dev = allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    manifest, protocol = checked()
    cases = cases_for_shard(protocol,shard)
    job = os.environ['SLURM_JOB_ID']
    with claim(EVAL,ARM,shard):
        out = EVAL/f'shard{shard}'/f'GPU_{job}'
        out.mkdir(parents=True)
        status = dict(status='running', job=job, node=dev['NodeList'], shard=shard, results=[],
                      manifest_sha256=manifest['identity_sha256'], recipe_sha256=manifest['recipe_sha256'],
                      phase='renderer_preflight')
        write(out/'status.json',status)
        try:
            status['renderer_probe'] = reset_probe(out/'reset',protocol)
            status['phase'] = 'checkpoint_preflight'
            rt, status['inference'] = restore(out,manifest)
            if shard:
                clean = read(proof_path(0))
                assert clean['manifest_sha256'] == manifest['identity_sha256']
                assert clean['interpolated_parameter_sha256'] == status['inference']['interpolated_parameter_sha256']
            policy = Policy(rt,ARM)
            install_evaluator()
            from isolated_render import test_ipc_equivalence
            (out/'IPC').mkdir()
            status['IPC'] = test_ipc_equivalence(policy,out/'IPC')
            policy.latencies.clear()
            policy.reset()
            assert policy.calls == 0 and not rt.reference_cache
            OUTPUT.mkdir(parents=True, exist_ok=True)
            budget = Budget(EVAL,OUTPUT,limit=ARM_LIMIT,per_case=CASE_LIMIT,max_active=1)
            model = dict(arm=ARM,step=5000,sha256=manifest['recipe_sha256'])
            status['phase'] = 'scoring'
            write(out/'status.json',status)
            score(rt,policy,out,cases,model,manifest,protocol,budget,status)
            assert len(status['results']) == 20
            status.update(status='completed',peak_torch_allocated_bytes=torch.cuda.max_memory_allocated())
        except BaseException:
            status.update(status='infrastructure_error',error=traceback.format_exc(),no_outcome_imputed=True)
            raise
        finally:
            write(out/'status.json',dict(status,finished_utc=now()))


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('shard',type=int,choices=range(7))
    run(parser.parse_args().shard)
