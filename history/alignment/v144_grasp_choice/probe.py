"""Test whether local wrist patches resolve clean grasp choices beyond pose."""

import os
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
import torch
from torch.nn import functional as F

from v6.data import Windows
from v33.common import allocation, digest, now, sha, write
from v67_arps.utils import fingerprint
from v94_parallel_predictive_evaluation.result_audit.audit import read
from v124_future_noise_medoid.screen import checked as native_plan, restore
from v142_projected_grasp.wrist_readout import coordinates, wrist_context

from .prepare import BASE, PLAN


def patches(values, xy, grid):
    relative = ((grid[None] - xy[:, None, None]) * 7).square().sum(dim=-1)
    # Each alternative uses the same local kernel and channel coordinates.
    weights = (-.5 * relative / .8**2).flatten(1).softmax(-1)
    return weights @ values.reshape(-1, values.shape[-1])


def score_model(train, test, labels):
    scale = np.maximum(train.std(axis=0), .02)
    x, y = train / scale, test / scale

    def objective(parameter):
        logits = x @ parameter
        loss = np.logaddexp(0, logits) - labels * logits
        return loss.mean() + .05 * np.dot(parameter, parameter), x.T @ (expit(logits) - labels) / len(x) + .10 * parameter

    fit = minimize(objective, np.zeros(x.shape[1]), method='L-BFGS-B', jac=True)
    assert fit.success and np.isfinite(fit.x).all(), fit.message
    return y @ fit.x


def tests():
    grid = coordinates()
    values = torch.zeros((14, 14, 2)); values[3, 9, 0] = 1.
    first, second = grid[3, 9], grid[10, 3]
    xy = torch.stack((first, second))
    original = patches(values, xy, grid)
    assert original[0, 0] > original[1, 0]
    assert torch.equal(original.flip(0), patches(values, xy.flip(0), grid))
    x = np.array([[-2.], [-1.], [1.], [2.]])
    pred = score_model(x, x, np.array([0., 0., 1., 1.]))
    assert (pred < 0).tolist() == [True, True, False, False]
    return dict(local_kernel_axes_and_order_exact=True, probe_fits_direction_without_offset=True)


@torch.no_grad()
def extract(rt, pairs, split):
    ds = Windows(split)
    grid = coordinates('cuda')
    projection = torch.randn((2048, 32), generator=torch.Generator().manual_seed(142)).cuda() / 32**.5
    rows = []
    for j, pair in enumerate(pairs):
        xy = torch.as_tensor(pair['candidate_xy'], device='cuda', dtype=torch.float32)
        for side, window in enumerate(pair['windows']):
            item = ds.at(window)
            assert item['split'] == split
            seed = 144000 + window['episode_index'] * 10000 + window['frame']
            hidden, meta = rt.action_conditioning_pass(item['current'], seed)
            assert meta['camera_order'] == ['external', 'wrist'] and not meta['GT_future_in_condition']
            wrist = wrist_context(hidden[17].float())
            p = patches(F.layer_norm(wrist, (wrist.shape[-1],)) @ projection, xy, grid)
            delta = (p[0] - p[1]).cpu().numpy()
            rows.append(dict(pair=j, window=window, correct_class=1-side, delta=delta.tolist(), pose_logit=pair['pose_logit'][side]))
        if (j+1) % 25 == 0:
            print('GRASP_CHOICE_FEATURES', split, j+1, flush=True)
    assert ds.coverage_report()['unique_windows'] == len(rows)
    return rows


def matrix(rows, name):
    aux = np.array([r['pose_logit'] for r in rows])[:, None]
    if name == 'pose':
        return aux
    vis = np.array([r['delta'] for r in rows])
    return vis if name == 'vision' else np.column_stack((aux, vis))


def evaluate(train, validation):
    y = np.array([r['correct_class'] for r in train])
    truth = np.array([r['correct_class'] for r in validation])
    output = {}
    for name in ('pose', 'vision', 'pose_and_vision'):
        predictions = score_model(matrix(train, name), matrix(validation, name), y)
        good = (predictions > 0) == truth
        output[name] = dict(correct=int(good.sum()), examples=len(good), both_choices_correct=int(good.reshape(-1,2).all(axis=1).sum()),
                            log_loss=float((np.logaddexp(0, predictions) - truth * predictions).mean()), logits=predictions.tolist())
    return output


def run():
    device = allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    plan = read(PLAN)
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    assert plan['clean_only'] and plan['independent_validation_fitted_on_training_only']
    assert all(sha(k) == v for k, v in plan['sources'].items())
    out = BASE / f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    if not plan['qualified_support']:
        write(out / 'completed.json', dict(status='insufficient_clean_matched_support', coverage=plan['coverage'], model_loaded=False, rollouts=0))
        return
    checked = tests()
    assert checked == plan['tests']
    rt = restore(out / 'runtime', native_plan())
    before = fingerprint(rt.model)
    rt.model.eval()
    train, validation = (extract(rt, plan['cases'][k], k) for k in ('train', 'validation'))
    assert fingerprint(rt.model) == before and rt.teacher is None
    metrics = evaluate(train, validation)
    write(out / 'completed.json', dict(status='clean_frozen_grasp_choice_complete', utc=now(), node=device['NodeList'], tests=checked,
                                      plan_sha256=plan['identity_sha256'], model_unchanged=True, train=train, validation=validation,
                                      metrics=metrics, Plus_frames=0, policy_updates=0, rollouts=0))
    print({k: {m: v for m, v in values.items() if m != 'logits'} for k, values in metrics.items()}, flush=True)


if __name__ == '__main__':
    run()
