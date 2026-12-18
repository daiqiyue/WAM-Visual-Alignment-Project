"""Measure and qualify localization in attention actually used by the native actor."""

from argparse import ArgumentParser
from contextlib import contextmanager
from math import log, sqrt
import os
from pathlib import Path
from statistics import median

import numpy as np

from v33.common import allocation, digest, now, sha, write
from v166_clean_object_motion_readout.probe import read, slurm_done
from v179_dense_wrist_alignment.qualify import direct_wrist
from v182_joint_object_localization import probe as labels


BASE = Path(__file__).resolve().parent
PLAN = BASE / 'plan.json'


def first_reader(runtime):
    return runtime.model.action_model.native.model.transformer_blocks[0].attn1


@contextmanager
def capture(reader, values=False):
    assert reader.processor.__class__.__name__ == 'AttnProcessor2_0'
    assert reader.norm_q is None and reader.norm_k is None and reader.group_norm is None and not reader.norm_cross
    records = {k: [] for k in ('q', 'k', 'v', 'out', 'mask')}

    def before_call(module, args, kwargs):
        mask = kwargs.get('attention_mask', args[2] if len(args) > 2 else None)
        records['mask'].append(mask is None)

    def observe(which):
        def hook(module, args, tensor):
            records[which].append(tensor)
        return hook

    def before_output(module, args):
        records['out'].append(args[0])

    handles = [reader.register_forward_pre_hook(before_call, with_kwargs=True)]
    for key in ('q', 'k', 'v') if values else ('q', 'k'):
        handles.append(getattr(reader, 'to_' + key).register_forward_hook(observe(key)))
    if values:
        handles.append(reader.to_out[0].register_forward_pre_hook(before_output))
    try:
        yield records
    finally:
        for handle in handles:
            handle.remove()


def wrist_log_distribution(q, k, heads):
    import torch

    batch, queries, width = q.shape
    assert queries == 9 and k.shape == (batch, 784, width) and width % heads == 0
    dim = width // heads
    # Condition on the original current wrist slot and exclude the proprio query.
    # This objective does not set the total mass allocated to either view.
    wrist = k.reshape(batch, 2, 14, 2, 14, width)[:, 0, :, 1].reshape(batch, 196, width)
    query = q[:, 1:].reshape(batch, 8, heads, dim).transpose(1, 2).float()
    key = wrist.reshape(batch, 196, heads, dim).transpose(1, 2).float()
    logits = (query @ key.transpose(-1, -2)) / sqrt(dim)
    normalized = logits.log_softmax(dim=-1).reshape(-1, 196)
    return torch.logsumexp(normalized, dim=0) - log(len(normalized))


def loss(distribution, target):
    import torch

    weight = torch.as_tensor(target, device=distribution.device, dtype=torch.float32)
    return -(distribution * (weight / weight.sum())).sum()


def tests():
    import torch

    q = torch.ones((2, 9, 8), requires_grad=True)
    k = torch.zeros((2, 2, 14, 2, 14, 8))
    k[:, 0, 3, 1, 5] = 8
    k[:, 1, 7, 1, 7] = 90
    k[:, 0, 8, 0, 3] = 100
    k.requires_grad_(True)
    found = wrist_log_distribution(q, k.reshape(2, 784, 8), 2)
    assert found.argmax() == 3 * 14 + 5 and torch.isclose(found.exp().sum(), torch.tensor(1.))
    target = np.eye(196)[3 * 14 + 5]
    value = loss(found, target)
    value.backward()
    assert q.grad[:, 1:].abs().sum() > 0 and torch.count_nonzero(q.grad[:, 0]) == 0
    assert k.grad[:, 0, :, 1].abs().sum() > 0
    assert torch.count_nonzero(k.grad[:, 0, :, 0]) == torch.count_nonzero(k.grad[:, 1]) == 0
    return True


def freeze():
    from v124_future_noise_medoid.screen import PLAN as START, checked as policy_plan

    assert not PLAN.exists() and not os.environ.get('CUDA_VISIBLE_DEVICES') and tests()
    data = read(labels.LABELS)
    previous = labels.BASE / 'verified.json'
    proof = read(previous)
    slurm_done(proof['job'])
    assert data['original_clean_only'] and proof['original_clean_only']
    assert len(data['rows']['validation']) == 233 and len(data['rows']['train']) == 1022
    sample = {}
    for r in data['rows']['train']:
        window = r['window']
        sample.setdefault(window['task_index'], window)
    assert len(sample) == 6
    files = (labels.LABELS, Path(labels.__file__), START, previous, Path(__file__), BASE/'audit.py', BASE/'PROBE_GPU.sbatch')
    plan = dict(utc=now(), source=str(labels.LABELS), checkpoint=policy_plan()['checkpoint_sha256'],
                gradients=list(sample.values()), original_clean_only=True, action_readers=[0],
                fixed_wrong_offset=[5, 7], sources={str(f):sha(f) for f in files},
                metric='actual four inference samples, wrist conditional mass in the two soft object locations vs equal area shifted')
    plan['identity_sha256'] = digest(plan)
    write(PLAN, plan)


def checked():
    plan = read(PLAN)
    assert plan['identity_sha256'] == digest({k:v for k,v in plan.items() if k!='identity_sha256'})
    assert plan['original_clean_only'] and all(sha(f)==h for f,h in plan['sources'].items())
    return plan


def run():
    import torch
    from v6.checkpoint import rng
    from v6.data import Windows
    from v34.verify_training import same_values
    from v67_arps.utils import fingerprint
    from v108_attention_diagnosis.attention import summarize
    from v124_future_noise_medoid.screen import checked as policy_plan, restore
    from v159_carried_region_alignment.qualify import actor

    device = allocation()
    assert 'H100' in torch.cuda.get_device_name().upper() and tests()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    p = checked()
    base = policy_plan()
    assert base['checkpoint_sha256'] == p['checkpoint']
    job = os.environ['SLURM_JOB_ID']
    out = BASE / f'GPU_{job}'
    out.mkdir()
    runtime = restore(out/'runtime', base)
    identity = fingerprint(runtime.model)
    reader = first_reader(runtime)
    entries = read(p['source'])['rows']
    observed = []
    bitwise = None
    validation = Windows('validation')
    runtime.model.eval()
    with torch.no_grad():
        for i, entry in enumerate(entries['validation']):
            w = entry['window']
            obs = validation.at(w)['current']
            seed = 186000 + 10000*w['episode_index'] + w['frame']
            if i == 0:
                before = rng()
                original = runtime.predict_action(obs, seed)
                assert same_values(before, rng())
            with capture(reader, values=i==0) as projections:
                commands = runtime.predict_action(obs, seed)
            assert projections['mask'] == [True]*4 and len(projections['q']) == len(projections['k']) == 4
            if i == 0:
                assert np.array_equal(commands, original) and same_values(before, rng())
                bitwise = [summarize(*(projections[key][j] for key in ('q','k','v','out')), reader.heads, 'native_dense784')
                           ['observed_SDPA_relative_L2'] for j in range(4)]
            probabilities = torch.stack([wrist_log_distribution(q,k,reader.heads).exp() for q,k in
                                          zip(projections['q'], projections['k'], strict=True)]).cpu().numpy()
            observed.append(probabilities)
            if (i+1) % 50 == 0:
                print('OBSERVED_ACTION_ATTENTION', i+1, flush=True)
    data = Windows('train')
    runtime.train_mode()
    video = [v for v in runtime.e.transformer.parameters() if v.requires_grad]
    query = [v for v in reader.to_q.parameters() if v.requires_grad]
    assert video and query
    gradient = []
    for i, window in enumerate(p['gradients']):
        row = next(r for r in entries['train'] if r['window'] == window)
        item = data.at(window)
        with capture(reader) as projections:
            regular, memory = actor(runtime, item, 186000+i)
        assert projections['mask'] == [True] and len(projections['q']) == len(projections['k']) == 1
        distribution = wrist_log_distribution(projections['q'][0], projections['k'][0], reader.heads)
        auxiliary = loss(distribution, labels.label_density([row])[0,1])
        ordinary, = torch.autograd.grad(regular, memory, retain_graph=True)
        wrist, *values = torch.autograd.grad(auxiliary, [memory, *video, *query], allow_unused=True)
        direct_wrist(wrist)
        norms = [sum(float(v.float().square().sum()) for v in part if v is not None)**.5 for part in (values[:len(video)],values[len(video):])]
        ratio = float(ordinary.float().norm()/wrist.float().norm())
        assert min(norms + [ratio]) > 0 and np.isfinite(norms + [ratio]).all()
        gradient.append(dict(window=window, video_lora_norm=norms[0], action_q_lora_norm=norms[1],
                             action_to_aux_ratio=ratio, aux=float(auxiliary.detach()), direct_current_wrist_only=True))
    assert identity == fingerprint(runtime.model) and runtime.teacher is None
    maps = out/'wrist_attention.npy'
    np.save(maps, np.asarray(observed, dtype=np.float32), allow_pickle=False)
    write(out/'completed.json',dict(utc=now(),job=job,node=device['NodeList'],plan=p['identity_sha256'],
          action_and_RNG_bitwise_unchanged=True, SDPA_first_window_error=bitwise, pilot_gradients=gradient,
          memory_based_calibration=.15*median(row['action_to_aux_ratio'] for row in gradient),
          maps_sha256=sha(maps), val_sha256=digest([r['window'] for r in entries['validation']]),
          policy_weights_unchanged=True, policy_updates=0, new_rollouts=0))


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--freeze', action='store_true')
    args = cli.parse_args()
    freeze() if args.freeze else run()
