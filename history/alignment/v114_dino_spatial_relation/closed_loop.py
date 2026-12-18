"""Lock native development cases and restore the independently verified model."""
import random
from pathlib import Path

from v33.common import ROOT, digest, sha, write
from v110_key_selected_evaluation.common import checked_plan as native_evaluation
from v112_fresh_head_evaluation.common import BASE as FRESH_EVAL
from v112_fresh_head_evaluation.budget import used_bytes

from .production import ASSETS, BASE, checked_plan, read, reserve

EVAL = BASE / 'closed_loop'
OUTPUT = ASSETS / 'closed_loop'
MANIFEST = BASE / 'closed_loop_manifest.json'
FAMILY = 'v114_native_spatial'
ARM = 'spatial'
PER_CASE_BYTES = 64_000_000
SOURCE_PATHS = (
    'v114_dino_spatial_relation/closed_loop.py',
    'v114_dino_spatial_relation/closed_loop_gpu.py',
    'v114_dino_spatial_relation/closed_loop_audit.py',
    'v114_dino_spatial_relation/CLOSED_LOOP_GPU.sbatch',
    'v114_dino_spatial_relation/CLOSED_LOOP_CPU.sbatch',
    'v110_key_selected_evaluation/common.py',
    'v110_key_selected_evaluation/audit.py',
    'v110_key_selected_evaluation/inference.py',
    'v110_key_selected_evaluation/policy.py',
    'v94_parallel_predictive_evaluation/reset_probe.py',
    'v94_parallel_predictive_evaluation/result_audit/audit.py',
    'v3/evaluate.py',
    'v33/evaluate.py',
    'v34/evaluate_repair.py',
    'v34/evaluation_claim.py',
    'v80_native7500_evaluation/evaluate.py',
    'v94_parallel_predictive_evaluation/budget.py',
    'v100_native_relation_evaluation/budget.py',
    'scripts/isolated_render.py',
)


def build_manifest():
    production = checked_plan()
    native, protocol = native_evaluation()
    assert sha(production['evaluation_protocol']) == production['evaluation_protocol_sha256']
    assert read(production['evaluation_protocol']) == protocol
    case_ids = [c['case_id'] for c in protocol['cases']]
    measurements_path = FRESH_EVAL / 'historical_case_bytes.json'
    largest_by_case = dict.fromkeys(case_ids, 0)
    for row in read(measurements_path)['measurements']:
        if row['case_id'] in largest_by_case:
            largest_by_case[row['case_id']] = max(largest_by_case[row['case_id']], row['bytes'])
    assert all(largest_by_case.values())
    historical_bytes = sum(largest_by_case.values())
    assert historical_bytes + PER_CASE_BYTES < production['evaluation_reserve_bytes']
    manifest = dict(
        family=FAMILY, production_sha256=production['identity_sha256'],
        reference_execution_sha256=native['identity_sha256'], protocol_sha256=protocol['identity_sha256'],
        cases=case_ids, shard_size=20, shards=7,
        storage_limit_bytes=production['evaluation_reserve_bytes'], per_case_bytes=PER_CASE_BYTES,
        historical_per_case_max_sum_bytes=historical_bytes, historical_measurements_sha256=sha(measurements_path),
        matched_reference_arm='none', matched_reference_training_steps=20000,
        selection_rule='min full142 clean action FM',
        clean_gate='verified execution only; independent of clean wins and losses',
        scope='One training seed, exposed LIBERO-10/Long visual development subset',
        sources={name: sha(ROOT / 'alignment' / name) for name in SOURCE_PATHS},
    )
    manifest['identity_sha256'] = digest(manifest)
    return manifest


def checked_evaluation():
    manifest = read(MANIFEST)
    assert manifest == build_manifest()
    _, protocol = native_evaluation()
    assert len(set(manifest['cases'])) == len(manifest['cases']) == 140
    assert [case['suite'] for case in protocol['cases']] == ['clean'] * 20 + ['plus'] * 120
    return manifest, protocol


def cases_for_shard(manifest, protocol, shard):
    assert 0 <= shard < manifest['shards']
    start = shard * manifest['shard_size']
    stop = start + manifest['shard_size']
    cases = protocol['cases'][start:stop]
    assert len(cases) == 20 and [c['case_id'] for c in cases] == manifest['cases'][start:stop]
    return cases


def pinned_model(plan):
    from v107_action_key_main.helpers import select_checkpoint

    proof = read(BASE / 'production_verified.json')
    receipt = BASE / 'training_completed.json'
    assert proof['status'] == 'native_DINO_spatial_20000_fit_independently_verified'
    assert proof['production_plan_sha256'] == plan['identity_sha256']
    assert proof['training_receipt_sha256'] == sha(receipt)
    result = read(receipt)['result']
    assert proof['train_entries'] == result['updates'] == plan['updates'] == 20000
    assert result['teacher_removal_actions_exact'] and result['initial_parameters_sha256'] == plan['initial_parameters_sha256']
    chosen = select_checkpoint(result['checkpoints'], result['validation'])
    assert chosen == result['selected_checkpoint'] == proof['checkpoint']
    cp = chosen['receipt']
    assert cp['exact_training_resume_available'] and not cp['tensor_or_optimizer_precision_changed']
    assert Path(cp['path']).stat().st_size == cp['bytes'] and sha(cp['path']) == cp['sha256']
    return dict(arm=ARM, step=chosen['step'], sha256=cp['sha256'], receipt=cp)


def admit():
    import os
    from v111_scratch_multilayer_head.common import storage_snapshot_lock

    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    manifest, _ = checked_evaluation()
    plan = checked_plan()
    model = pinned_model(plan)
    with storage_snapshot_lock():
        measurement = reserve(plan)
        used_eval = used_bytes(OUTPUT)
        # Preflight assets and every subsequent trial must fit with existing files.
        assert used_eval + PER_CASE_BYTES <= manifest['storage_limit_bytes']
        write(EVAL / 'capacity_admission.json', dict(
            passed=True, CPU_job=os.environ['SLURM_JOB_ID'], manifest_sha256=manifest['identity_sha256'],
            production_verification_sha256=sha(BASE / 'production_verified.json'),
            step=model['step'], checkpoint_sha256=model['sha256'], evaluation_used_bytes=used_eval,
            measurement=measurement,
        ))


def restore(out, plan):
    import numpy as np
    import torch
    from v92_checkpoint_io.checkpoint import load
    from wrappers.models import CurrentObservation
    from .runtime import Runtime

    model = pinned_model(plan)
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    runtime = Runtime(out, ARM, inference=True)
    state = load(model['receipt'], runtime, plan, opt=None)
    assert state['step'] == model['step'] and state['exact_training_resume_available']
    actual = dict(runtime.model.named_parameters())
    assert len(state['parameters']) == 336
    assert all(torch.equal(actual[name].detach().cpu(), value) for name, value in state['parameters'].items())
    del state
    head = runtime.model.action_model
    assert not hasattr(head, 'predictor') and runtime.teacher is None
    assert not hasattr(runtime.model, 'alignment_projector')

    native, _ = native_evaluation()
    first = native['preflight_current_input']
    assert sha(first['path']) == first['sha256']
    with np.load(first['path'], allow_pickle=False) as item:
        assert set(item.files) == {'image', 'wrist_image', 'proprio', 'instruction'}
        current = CurrentObservation(item['image'], item['wrist_image'], item['proprio'], str(item['instruction'].item()))

    routes, positions, handles = [], [], []

    def observe(index):
        def hook(module, args, kwargs):
            query = args[0] if args else kwargs['hidden_states']
            memory = kwargs['encoder_hidden_states']
            assert query.shape[1] == 9 and memory.shape[1:] == (784, 2048)
            routes.append(index)
        return hook

    for i in range(8):
        handles.append(head.native.model.transformer_blocks[2*i].attn1.register_forward_pre_hook(observe(i), with_kwargs=True))
    handles.append(head.native.position_embedding.register_forward_pre_hook(
        lambda module, args: positions.append(args[0].detach().cpu().tolist())))
    try:
        before = runtime.predict_action(current, 7)
        assert routes == list(range(8)) * 4
        assert positions and all(value == list(range(8)) for value in positions)
    finally:
        for handle in handles:
            handle.remove()
    runtime.model.eval().requires_grad_(False)
    after = runtime.predict_action(current, 7)
    assert after.shape == (8, 7) and np.isfinite(after).all() and np.array_equal(before, after)
    assert head._memories is None and head.routing_trace == list(range(8)) * 4
    with torch.no_grad():
        _, mapping = runtime.action_conditioning_pass(current, 7)
    assert not mapping['GT_future_in_condition'] and mapping['latent_rgb_groups'] == [[0], [2, 4, 6, 8]]
    contract = dict(family=FAMILY, checkpoint_step=model['step'], checkpoint_sha256=model['sha256'],
                    strict_FP32_trainable_tensors=336, original_native784_retained=True,
                    actual_reader_indices=routes, actual_action_positions=positions,
                    current_RGB_only=True, future_noise_latent_slots_present=True, online_teacher=False,
                    pre_freeze_and_frozen_physical_actions_exact=True, optimizer_updates=0)
    write(Path(out) / 'inference_contract.json', contract)
    return runtime, contract, model
