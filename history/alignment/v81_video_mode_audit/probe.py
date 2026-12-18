"""Compare actual video training/inference forwards at fixed inputs and noise."""
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import traceback

import numpy as np
import torch

from v33.common import ROOT, SHARED, write, now, sha, digest
from v67_arps.common import allocation, sources, plan as training_plan
from v67_arps.runtime import Runtime
from v67_arps.utils import fingerprint
from v6.checkpoint import load
from v6.data import Windows
from v68_interface_audit.probe import seeded_native, state_input, physical

BASE = ROOT / 'alignment/v81_video_mode_audit'
ASSETS = SHARED / 'assets/cosmos_visual_alignment/v81_video_mode_audit'


def tensor_hash(value):
    return hashlib.sha256(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def difference(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype
    a, b = a.detach().cpu(), b.detach().cpu()
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    delta = a.double() - b.double()
    reference_hash, candidate_hash = tensor_hash(a), tensor_hash(b)
    return dict(shape=list(a.shape), dtype=str(a.dtype), exact=bool(torch.equal(a, b)),
                bitwise_exact=reference_hash == candidate_hash,
                reference_sha256=reference_hash, candidate_sha256=candidate_hash,
                max_abs=float(delta.abs().max()), mean_abs=float(delta.abs().mean()),
                reference_RMS=float(a.double().square().mean().sqrt()),
                relative_L2=float(delta.norm() / a.double().norm().clamp_min(1e-20)))


def forward(runtime, item, video_seed, training):
    if training:
        runtime.train_mode()
    else:
        runtime.model.eval()
    random.seed(81000 + video_seed)
    np.random.seed(81000 + video_seed)
    torch.manual_seed(81000 + video_seed)
    torch.cuda.manual_seed_all(81000 + video_seed)
    observed = []
    flows = []

    def observe(module, args, kwargs):
        observed.append(dict(training=bool(module.training), grad_enabled=torch.is_grad_enabled(),
                             gradient_checkpointing=getattr(module, 'gradient_checkpointing', None),
                             inputs={key:dict(shape=list(kwargs[key].shape), dtype=str(kwargs[key].dtype),
                                              sha256=tensor_hash(kwargs[key]))
                                     for key in ['hidden_states', 'condition_mask', 'timestep',
                                                 'encoder_hidden_states', 'padding_mask']}))

    def output(module, args, result):
        flow = result[0]
        assert torch.isfinite(flow).all()
        flows.append(flow.detach().cpu().clone())

    before = runtime.e.transformer.register_forward_pre_hook(observe, with_kwargs=True)
    after = runtime.e.transformer.register_forward_hook(output)
    try:
        # This is the original actual training/inference path, including its
        # enable_grad/no_grad decision and native mixed-precision clock.
        features, mapping = runtime.action_conditioning_pass(item['current'], video_seed)
        assert len(observed) == len(flows) == 1
        assert observed[0]['training'] is training
        assert observed[0]['grad_enabled'] is training
        graph = {str(k):bool(v.requires_grad) for k, v in features.items()}
        assert all(value is training for value in graph.values())
        detached = {k:v.detach().cpu().clone() for k, v in features.items()}
        assert set(detached) == {8, 17, 27}
        assert mapping['GT_future_in_condition'] is False
        assert mapping['condition_input_fields'] == ['current_rgb', 'instruction']
        del features
    finally:
        before.remove()
        after.remove()
    torch.cuda.synchronize()
    return dict(features=detached, flow=flows[0], forward=observed[0],
                feature_requires_grad=graph, mapping=mapping)


def actions(runtime, captured, item, seed):
    runtime.model.action_model.eval()
    features = {k:v.cuda() for k, v in captured['features'].items()}
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        _, learned = runtime.model.action_model.memory(features)
    result = {}
    for route, context in [('learned32', learned), ('native_dense784', features[17])]:
        normalized = seeded_native(runtime, context, state_input(runtime, item), seed)
        action = physical(runtime, normalized)
        assert isinstance(action, np.ndarray) and action.shape == (8, 7) and np.isfinite(action).all()
        environment_action = action.copy()
        environment_action[:, 6] = np.where(environment_action[:, 6] < .5, 1, -1)
        result[route] = dict(normalized=normalized.detach().cpu(),
                             environment=torch.from_numpy(environment_action))
    return result


def comparison(reference, candidate, reference_actions, candidate_actions):
    return dict(flow=difference(reference['flow'], candidate['flow']),
                hidden={str(k):difference(reference['features'][k], candidate['features'][k])
                        for k in [8, 17, 27]},
                actions={route:{kind:difference(reference_actions[route][kind], candidate_actions[route][kind])
                                for kind in ['normalized', 'environment']}
                         for route in ['learned32', 'native_dense784']})


def main():
    allocation()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    p = json.loads((BASE / 'plan.json').read_text())
    assert p['identity_sha256'] == digest({k:v for k,v in p.items() if k != 'identity_sha256'})
    for filename, wanted in p['sources'].items():
        assert sha(ROOT / filename) == wanted, filename
    sources(training_plan())
    from v34 import safe_storage
    safe_storage.BASE = BASE
    capacity = safe_storage.storage_check(5_000_000)
    out = ASSETS / ('GPU_' + os.environ['SLURM_JOB_ID'])
    assert not out.exists()
    out.mkdir(parents=True)
    write(BASE / 'running.json', dict(status='running', GPU_job=os.environ['SLURM_JOB_ID'],
                                     plan_sha256=p['identity_sha256'], new_updates=0, new_rollouts=0))
    data = Windows('validation')
    runtime = Runtime(BASE / ('runtime_' + os.environ['SLURM_JOB_ID']), 'none', inference=True)
    # Old observers enforce32 tokens; remove their logging-only assertions for
    # the already verified explicit native784 diagnostic reference.
    for handle in runtime._observers:
        handle.remove()
    runtime._observers = []
    rows, stages = [], []
    for stage in ['C0', 'none20000']:
        if stage == 'none20000':
            assert sha(p['model']['checkpoint']) == p['model']['sha256']
            payload = load(p['model']['checkpoint'], runtime)
            assert payload['step'] == 20000
            del payload
        initial = fingerprint(runtime.model)
        dropout = {name:float(m.p) for name,m in runtime.e.transformer.named_modules()
                   if isinstance(m, torch.nn.modules.dropout._DropoutNd)}
        for index in p['validation_indices']:
            item = data.get(index)
            assert item['key'] == p['validation_sample_keys'][str(index)]
            for family, offset in p['seed_families'].items():
                seed = offset + index
                captures = [forward(runtime, item, seed, training) for training in [False, False, True]]
                assert captures[0]['forward']['inputs'] == captures[1]['forward']['inputs'] == captures[2]['forward']['inputs']
                sampled = [actions(runtime, c, item, seed) for c in captures]
                row = dict(stage=stage, index=index, sample=item['key'], task_index=item['task_index'],
                           seed_family=family, video_seed=seed, forwards=[c['forward'] for c in captures],
                           feature_requires_grad=[c['feature_requires_grad'] for c in captures],
                           eval_repeat=comparison(captures[0], captures[1], sampled[0], sampled[1]),
                           actual_train_vs_eval=comparison(captures[0], captures[2], sampled[0], sampled[2]),
                           initial_inputs_exact=True, GT_future_in_condition=False)
                rows.append(row)
                print(json.dumps(dict(stage=stage, index=index, seed_family=family,
                                      max_hidden_delta={k:v['max_abs'] for k,v in row['actual_train_vs_eval']['hidden'].items()},
                                      action_delta={k:v['environment']['max_abs'] for k,v in row['actual_train_vs_eval']['actions'].items()})), flush=True)
                del captures, sampled, row
                gc.collect()
                torch.cuda.empty_cache()
                write(out / 'progress.json', dict(status='running', rows=rows, new_updates=0, new_rollouts=0))
        final = fingerprint(runtime.model)
        assert initial == final
        assert all(param.grad is None for param in runtime.model.parameters())
        stages.append(dict(stage=stage, trainable_parameters_unchanged=True,
                           fingerprint_before=initial, fingerprint_after=final,
                           no_parameter_gradients_accumulated=True, video_dropout=dropout))
    expected = 2 * len(p['validation_indices']) * len(p['seed_families'])
    assert len(rows) == expected
    result = dict(status='completed', utc=now(), GPU_job=os.environ['SLURM_JOB_ID'],
                  GPU_name=torch.cuda.get_device_name(), plan_sha256=p['identity_sha256'],
                  rows=rows, stages=stages, capacity=capacity,
                  windows=len(p['validation_indices']), episodes=len({r['sample'].split(':')[0] for r in rows}),
                  peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                  new_updates=0, new_rollouts=0, backward_calls=0, optimizer_constructed=False,
                  interpretation='Same input/noise actual train/eval forward diagnostic, not a new policy or closedloop score. Noise families are paired observations, not independent demonstrations.')
    write(out / 'completed.json', result)
    write(BASE / 'GPU_completed.json', dict(status='completed', results=str(out),
                                          source_sha256=sha(out / 'completed.json'),
                                          GPU_job=os.environ['SLURM_JOB_ID'], plan_sha256=p['identity_sha256']))


if __name__ == '__main__':
    try:
        main()
    except Exception:
        write(BASE / 'failed.json', dict(status='failed', GPU_job=os.environ.get('SLURM_JOB_ID'),
                                        traceback=traceback.format_exc(), new_updates=0, new_rollouts=0))
        raise
