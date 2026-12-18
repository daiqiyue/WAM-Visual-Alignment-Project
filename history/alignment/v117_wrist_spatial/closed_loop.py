"""Lock and restore the wrist-only checkpoint for the matched case protocol."""
import os
from pathlib import Path
import random

from v33.common import ROOT, digest, now, sha, write
from v107_action_key_main.helpers import select_checkpoint
from v110_key_selected_evaluation.common import checked_plan as native_evaluation
from v111_scratch_multilayer_head.common import storage_snapshot_lock

from .production import ASSETS, BASE, checked_plan, read, reserve

EVAL = BASE / 'closed_loop'
OUTPUT = ASSETS / 'closed_loop'
ARM = 'wrist'
FAMILY = 'v117_wrist_spatial'
MANIFEST = EVAL / 'manifest.json'


def model(p):
    verified = read(BASE / 'production_verified.json')
    assert verified['status'] == 'native_DINO_wrist_20000_fit_independently_verified' and verified['train_entries'] == 20000
    assert verified['production_plan_sha256'] == p['identity_sha256']
    path = BASE / 'training_completed.json'
    assert verified['training_receipt_sha256'] == sha(path)
    r = read(path)['result']
    chosen = select_checkpoint(r['checkpoints'], r['validation'])
    assert chosen == verified['checkpoint'] == r['selected_checkpoint']
    cp = chosen['receipt']
    assert cp['exact_training_resume_available'] and not cp['tensor_or_optimizer_precision_changed']
    assert Path(cp['path']).stat().st_size == cp['bytes'] and sha(cp['path']) == cp['sha256']
    return dict(arm=ARM, step=chosen['step'], sha256=cp['sha256'], receipt=cp)


def cases_for_shard(m, protocol, shard):
    assert 0 <= shard < 7
    start = 20*shard
    selected = protocol['cases'][start:start+20]
    assert [r['case_id'] for r in selected] == m['cases'][start:start+20] and len(selected) == 20
    assert {r['suite'] for r in selected} == ({'plus'} if shard else {'clean'})
    return selected


def checked_evaluation():
    p = checked_plan()
    m = read(MANIFEST)
    assert m['identity_sha256'] == digest({k: v for k, v in m.items() if k != 'identity_sha256'})
    assert m['production_plan_sha256'] == p['identity_sha256'] and m['family'] == FAMILY
    assert m['training_proof_sha256'] == sha(BASE / 'production_verified.json')
    source_plan, protocol = native_evaluation()
    assert m['reference_execution_sha256'] == source_plan['identity_sha256']
    assert m['protocol_sha256'] == protocol['identity_sha256'] and read(p['evaluation_protocol']) == protocol
    assert len(set(m['cases'])) == len(protocol['cases']) == 140
    assert all(sha(ROOT / name) == h for name, h in m['sources'].items())
    return m, protocol, p, source_plan


def admit():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and not MANIFEST.exists()
    p = checked_plan()
    selected = model(p)
    source_plan, protocol = native_evaluation()
    assert read(p['evaluation_protocol']) == protocol
    sites = ('closed_loop.py', 'evaluate.py', 'audit.py', 'EVAL_CPU.sbatch', 'EVAL_GPU.sbatch')
    sources = {str((BASE / name).relative_to(ROOT)): sha(BASE / name) for name in sites}
    for relative in ('alignment/v114_dino_spatial_relation/closed_loop_gpu.py',
                     'alignment/v110_key_selected_evaluation/policy.py', 'alignment/v3/evaluate.py',
                     'alignment/v33/evaluate.py', 'alignment/v94_parallel_predictive_evaluation/reset_probe.py'):
        sources[relative] = sha(ROOT / relative)
    m = dict(family=FAMILY, production_plan_sha256=p['identity_sha256'],
             training_proof_sha256=sha(BASE / 'production_verified.json'),
             reference_execution_sha256=source_plan['identity_sha256'], protocol_sha256=protocol['identity_sha256'],
             cases=[r['case_id'] for r in protocol['cases']], checkpoint_sha256=selected['sha256'],
             checkpoint_step=selected['step'], storage_limit_bytes=p['evaluation_reserve_bytes'],
             per_case_bytes=64_000_000, scope='Same exposed LIBERO-10/Long dev cases as uniform spatial/control', sources=sources)
    for shard in range(7):
        cases_for_shard(m, protocol, shard)
    m['identity_sha256'] = digest(m)
    with storage_snapshot_lock():
        measurement = reserve(p)
        write(MANIFEST, m)
        write(EVAL / 'capacity_admission.json', dict(status='admitted_fixed_wrist_evaluation', CPU_job=os.environ['SLURM_JOB_ID'],
              utc=now(), identity_sha256=m['identity_sha256'], measurement=measurement))


def restore(out, p, native):
    import numpy as np
    import torch
    from v92_checkpoint_io.checkpoint import load
    from wrappers.models import CurrentObservation
    from .runtime import Runtime

    selected = model(p)
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    runtime = Runtime(out, inference=True)
    x = load(selected['receipt'], runtime, p, opt=None)
    assert x['step'] == selected['step'] and len(x['parameters']) == 336
    parameters = dict(runtime.model.named_parameters())
    assert all(torch.equal(parameters[name].detach().cpu(), value) for name, value in x['parameters'].items())
    del x
    first = native['preflight_current_input']
    assert sha(first['path']) == first['sha256'] and runtime.teacher is None
    with np.load(first['path'], allow_pickle=False) as d:
        assert set(d.files) == {'image', 'wrist_image', 'proprio', 'instruction'}
        current = CurrentObservation(d['image'], d['wrist_image'], d['proprio'], str(d['instruction'].item()))
    head = runtime.model.action_model
    assert not hasattr(head, 'predictor') and not hasattr(runtime.model, 'alignment_projector')
    route, positions = [], []

    def hook(index):
        def record(module, args, kwargs):
            query = args[0] if args else kwargs['hidden_states']
            assert query.shape[1] == 9 and kwargs['encoder_hidden_states'].shape[1:] == (784, 2048)
            route.append(index)
        return record

    listeners = [head.native.model.transformer_blocks[2*i].attn1.register_forward_pre_hook(hook(i), with_kwargs=True)
                 for i in range(8)]
    listeners.append(head.native.position_embedding.register_forward_pre_hook(
        lambda module, args: positions.append(args[0].detach().cpu().tolist())))
    try:
        before = runtime.predict_action(current, 7)
        assert route == list(range(8))*4 and positions and all(row == list(range(8)) for row in positions)
    finally:
        for listener in listeners:
            listener.remove()
    runtime.model.eval().requires_grad_(False)
    after = runtime.predict_action(current, 7)
    assert np.isfinite(after).all() and after.shape == (8, 7) and np.array_equal(before, after)
    assert head._memories is None and head.routing_trace == route
    with torch.no_grad():
        _, mapping = runtime.action_conditioning_pass(current, 7)
    assert not mapping['GT_future_in_condition'] and mapping['latent_rgb_groups'] == [[0], [2, 4, 6, 8]]
    contract = dict(family=FAMILY, checkpoint_sha256=selected['sha256'], checkpoint_step=selected['step'],
                    strict_tensors=336, actual_reader_indices=route, actual_action_positions=positions,
                    actual_memory_shape=[784, 2048], teacher_absent=True, true_future_input=False,
                    frozen_actions_exact=True, cameras=mapping['camera_order'])
    assert contract['cameras'] == ['external', 'wrist']
    write(out / 'inference_contract.json', contract)
    return runtime, selected, contract
