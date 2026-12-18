"""Read-only paired input interventions for the previously evaluated 32-token head."""
import json
import os
from collections import defaultdict
from pathlib import Path
from statistics import mean

import torch
from v6.checkpoint import load, restore_rng, rng
from v6.data import Windows
from v6.readout import tensor_digest
from v33.common import ROOT, allocation, now, sha, write
from v34.verify_training import same_values
from v67_arps.runtime import Runtime
from v68_interface_audit.native_memory_probe import pooled_native32
from v68_interface_audit.probe import seeded_native, state_input
from v108_attention_diagnosis.common import plan as existing_plan

BASE = Path(__file__).parent
OLD = ROOT / 'alignment/v68_interface_audit/native_memory_completed.json'
ROUTES = ('native_dense784', 'native_pooled32', 'learned32', 'learned32_rms',
          'pooled32_rms', 'repeat_current784_rms', 'pooled_spatial784_rms')


def rms(x):
    return x.float().square().mean().sqrt()


def with_rms(x, reference):
    return (x.float() * (rms(reference) / rms(x))).to(x.dtype)


def memories(dense, learned):
    assert dense.shape == (1, 784, 2048) and learned.shape == (1, 32, 2048)
    pooled = pooled_native32(dense)
    current = dense[:, :392]
    future = dense[:, 392:]
    repeat_current = torch.cat((current, with_rms(current, future)), dim=1)
    # Use the exact existing 2x4 pool features, expanded back to the original
    # T,row,camera,column layout. Expanding cannot recover within-bin detail.
    row = torch.arange(14, device=dense.device) * 2 // 14
    col = torch.arange(14, device=dense.device) * 4 // 14
    grid = pooled.reshape(1, 2, 2, 2, 4, 2048)
    coarse = grid[:, :, :, row[:, None], col[None, :], :]
    coarse = coarse.permute(0, 1, 3, 2, 4, 5).reshape_as(dense)
    result = dict(zip(ROUTES, (dense, pooled, learned, with_rms(learned, dense),
                              with_rms(pooled, dense), repeat_current,
                              with_rms(coarse, dense))))
    assert torch.equal(repeat_current[:, :392], dense[:, :392])
    assert all(abs(float(rms(result[key])/rms(dense))-1) < 0.003 for key in ROUTES[3:])
    return result


def score(runtime, context, item, seed):
    head = runtime.model.action_model.native
    state = state_input(runtime, item)
    actions = torch.from_numpy(item['actions'])[None].cuda().to(head.dtype)
    mask = torch.from_numpy(item['action_mask'])[None].cuda().float()
    initial = rng()
    try:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            fm = float(head(context.repeat(4, 1, 1), actions.repeat(4, 1, 1),
                            mask.repeat(4, 1, 1), state.repeat(4, 1, 1)))
        predicted = seeded_native(runtime, context, state, seed)
    finally:
        restore_rng(initial)
    assert same_values(initial, rng())
    mse = float(((predicted.float() - actions.float()).square()*mask).sum()/mask.sum())
    return dict(FM_loss=fm, sampled_normalized_MSE=mse, memory_rms=float(rms(context)),
                memory_tokens=context.shape[1])


def paired_summary(rows):
    groups = defaultdict(dict)
    for r in rows:
        assert r['route'] not in groups[r['index']]
        groups[r['index']][r['route']] = r
    assert len(groups) == 20 and all(set(g) == set(ROUTES) for g in groups.values())
    assert len({g[ROUTES[0]]['task_index'] for g in groups.values()}) == 10
    contrasts = {key: 'native_dense784' for key in ROUTES[1:]}
    contrasts.update(learned32_rms='learned32', pooled32_rms='native_pooled32')
    return {key: {metric: dict(
        mean=mean(g[key][metric] for g in groups.values()),
        paired_reference=contrasts[key] if key in contrasts else None,
        n_lower=sum(g[key][metric] < g[contrasts[key]][metric] for g in groups.values())
        if key in contrasts else None,
        mean_paired_delta=mean(g[key][metric]-g[contrasts[key]][metric] for g in groups.values())
        if key in contrasts else None)
        for metric in ('FM_loss', 'sampled_normalized_MSE', 'memory_rms')} for key in ROUTES}


@torch.no_grad()
def main():
    resources = allocation()
    torch.set_num_threads(int(os.environ['SLURM_CPUS_PER_TASK']))
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    p = existing_plan()
    assert p['validation_indices'] == json.loads((BASE/'locked.json').read_text())['indices']
    lock = json.loads((BASE/'locked.json').read_text())
    assert all(sha(BASE/name) == expected for name, expected in lock['new_sources'].items())
    assert sha(OLD) == lock['historical_scores_sha256']
    old = {(r['index'], r['route']): r for r in json.loads(OLD.read_text())['rows']
           if r['stage'] == 'none20000'}
    output = BASE / ('GPU_'+os.environ['SLURM_JOB_ID'])
    output.mkdir()
    runtime = Runtime(output/'runtime', 'none', inference=True)
    for observer in runtime._observers:
        observer.remove()
    runtime._observers = []
    checkpoint = p['model']['checkpoint']
    assert sha(checkpoint) == p['model']['sha256'] == lock['checkpoint_sha256']
    payload = load(checkpoint, runtime)
    assert payload['step'] == 20_000
    del payload
    runtime.model.eval().requires_grad_(False)
    parameters = tensor_digest(runtime.model)
    data = Windows('validation')
    rows = []
    for index in p['validation_indices']:
        item = data.get(index)
        seed = 900+index
        features, _ = runtime.action_conditioning_pass(item['current'], seed)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            _, learned = runtime.model.action_model.memory(features)
        for route, context in memories(features[17], learned).items():
            row = dict(index=index, route=route, sample=item['key'], task_index=item['task_index'],
                       **score(runtime, context, item, seed))
            if route in ROUTES[:3]:
                anchor = old[index, route]
                assert item['key'] == anchor['sample']
                for metric in ('FM_loss', 'sampled_normalized_MSE'):
                    assert abs(anchor[metric]-row[metric]) < 1e-6, (index, route, metric, anchor, row)
            rows.append(row)
        write(output/'progress.json', dict(status='running', verified_windows=len(rows)//len(ROUTES)))
        print(index, item['key'], [round(r['FM_loss'], 6) for r in rows[-len(ROUTES):]], flush=True)
    assert tensor_digest(runtime.model) == parameters
    verified = dict(status='completed', job=os.environ['SLURM_JOB_ID'], utc=now(),
                    lock_sha256=sha(BASE/'locked.json'), resources=resources,
                    anchored_reference_routes=60, rows=rows, summary=paired_summary(rows),
                    checkpoint_unchanged=True, new_updates=0, new_rollouts=0, new_checkpoints=0)
    write(output/'completed.json', verified)
    write(BASE/'completed.json', verified)


if __name__ == '__main__':
    main()
