"""Read a clean grasp-associated motion cue from frozen native video memory."""

import os

import numpy as np
import torch
from torch.nn import functional as F

from v6.data import Windows
from v33.common import allocation, digest, now, sha, write
from v67_arps.utils import fingerprint
from v124_future_noise_medoid.screen import checked as native_plan, restore
from v142_projected_grasp.wrist_readout import coordinates
from v144_grasp_choice.probe import patches, score_model

from .prepare_probe import BASE, PLAN, read, tests


MODELS = ('geometry', 'geometry_h17', 'geometry_first_reader')


def external_current(tokens):
    assert tokens.shape == (1, 784, 2048)
    return tokens.reshape(2, 14, 28, 2048)[0, :, :14].float()


def geometry(row):
    xy = (np.asarray(row['pair_px']) - 127.5) / 128
    relative = (np.asarray(row['pair_px']) - np.asarray(row['grip_px'])) / 128
    radius = np.linalg.norm(relative, axis=1)
    pair = np.column_stack((xy, xy**2, relative, radius))
    delta = pair[1] - pair[0]
    task = np.eye(10)[row['window']['task_index']]
    return np.concatenate((delta, np.outer(task, delta).ravel()))


def assert_reader(rt, item, seed, expected):
    native = rt.model.action_model.native
    captured = []
    handle = native.model.transformer_blocks[0].register_forward_pre_hook(
        lambda _m, _a, kw: captured.append(kw['encoder_hidden_states'].detach()), with_kwargs=True)
    try:
        rt.predict_action(item['current'], seed)
    finally:
        handle.remove()
    assert len(captured) == 4 and all(torch.equal(memory, expected) for memory in captured)


@torch.no_grad()
def extract(rt, source, split, check_route=False):
    dataset = Windows(split)
    grid = coordinates('cuda')
    compress = torch.randn((2048, 32), generator=torch.Generator().manual_seed(157000)).cuda() / 32**.5
    output = []
    for j, row in enumerate(source):
        window = row['window']
        observation = dataset.at(window)
        assert window['split'] == observation['split'] == split
        seed = 157000 + window['episode_index'] * 10000 + window['frame']
        hidden, meta = rt.action_conditioning_pass(observation['current'], seed)
        assert meta['camera_order'] == ['external', 'wrist'] and not meta['GT_future_in_condition']
        memory = rt.memories(hidden, observation['current'])[0]
        if j == 0 and check_route:
            assert_reader(rt, observation, seed, memory)
        candidates = (torch.as_tensor(row['pair_px'], device='cuda', dtype=torch.float32) - 127.5) / 128
        diff = {}
        for name, tokens in (('h17', hidden[17]), ('first_reader', memory)):
            field = external_current(tokens)
            representation = patches(F.layer_norm(field, (2048,)) @ compress, candidates, grid)
            diff[name] = (representation[1] - representation[0]).cpu().tolist()
        output.append(dict(window=window, correct=row['correct'], geometry=geometry(row).tolist(), **diff))
        if (j + 1) % 20 == 0:
            print('CLEAN_GRASP_MOTION_FEATURES', split, j + 1, flush=True)
    return output


def matrix(rows, setting):
    base = np.array([r['geometry'] for r in rows])
    if setting == MODELS[0]:
        return base
    return np.column_stack((base, np.array([r[setting.removeprefix('geometry_')] for r in rows])))


def fit(train, validation):
    target = np.array([r['correct'] for r in train])
    assert set(target) == {0, 1}
    return {setting: score_model(matrix(train, setting), matrix(validation, setting), target).tolist() for setting in MODELS}


def run():
    device = allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    plan = read(PLAN)
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    assert all(sha(path) == expected for path, expected in plan['sources'].items())
    assert plan['clean_only'] and plan['tests'] == tests()
    job = os.environ['SLURM_JOB_ID']
    out = BASE / f'PROBE_{job}'
    out.mkdir()
    report = dict(utc=now(), GPU_job=job, node=device['NodeList'], plan=plan['identity_sha256'], coverage=plan['coverage'],
                  shared_assets_written=0, policy_updates=0, new_rollouts=0, plus_images_read=0)
    if not plan['eligible']:
        write(out / 'completed.json', dict(report, status='insufficient_matched_support'))
        return
    rt = restore(out / 'runtime', native_plan())
    rt.model.eval()
    before = fingerprint(rt.model)
    train = extract(rt, plan['cases']['train']['rows'], 'train', check_route=True)
    val = extract(rt, plan['cases']['validation']['rows'], 'validation')
    assert before == fingerprint(rt.model) and rt.teacher is None
    write(out / 'completed.json', dict(report, status='completed_frozen_readout', train=train, validation=val,
          outputs=fit(train, val), policy_weights_unchanged=True, first_reader_inputs_bitwise_exact=True))


if __name__ == '__main__':
    run()
