"""Pair separate clean demonstrations whose grasp targets differ at nearby poses."""

import os
from collections import Counter
from pathlib import Path

import numpy as np

from v33.common import ROOT, digest, now, sha, write
from v94_parallel_predictive_evaluation.result_audit.audit import read
from v141_clean_carry_targets.pose_probe import LABEL, input_vector
from v142_projected_grasp.pose_action_control import GEOM, joined
from v142_projected_grasp.wrist_readout import coordinates
from v137_event_waypoint.mine import fit


BASE = Path(__file__).resolve().parent
PLAN = BASE / 'plan.json'
POSE_RADIUS = .70
MIN_SEPARATION = .75
MAX_SEPARATION = 2.50


def pair(rows, xy, scale):
    pose = np.asarray([r['observed_state_and_pose_change'][:8] for r in rows]) / scale
    elapsed = np.asarray([r['anchor'] / (r['anchor'] + 64.) for r in rows])
    dpose = np.linalg.norm(pose[:, None] - pose, axis=-1) / np.sqrt(pose.shape[-1])
    dxy = 7 * np.linalg.norm(xy[:, None] - xy, axis=-1)
    same_task = np.equal.outer([r['task'] for r in rows], [r['task'] for r in rows])
    different_demo = np.not_equal.outer([r['episode'] for r in rows], [r['episode'] for r in rows])
    safe = np.triu(same_task & different_demo & (dpose <= POSE_RADIUS)
                  & (dxy >= MIN_SEPARATION) & (dxy <= MAX_SEPARATION), 1)
    counts = dict(eligible_edges=int(safe.sum()), eligible_anchors=int(np.any(safe | safe.T, axis=1).sum()))
    ranked = sorted(zip(*np.nonzero(safe)), key=lambda p: (dpose[p] + .25 * abs(elapsed[p[0]] - elapsed[p[1]]), p))
    used, chosen = set(), []
    for ai, bi in ranked:
        a, b = int(ai), int(bi)
        if a in used or b in used:
            continue
        used.update((a, b))
        polarity = int(digest(['grasp_choice_order', rows[a]['episode'], rows[b]['episode'], rows[a]['anchor']])[:4], 16) % 2
        order = [a, b] if polarity == 0 else [b, a]
        chosen.append(dict(indices=order, same_task=rows[a]['task'], pose_distance=float(dpose[a, b]),
                           actual_targets_apart_tokens=float(dxy[a, b])))
    return chosen, counts


def clock_clean(rows, labels, validation):
    x, z = (input_vector(group, 'task_elapsed_pose') for group in (rows, validation))
    held = fit(x, labels, z).clip(-1, 1)
    folds = np.array([int(digest(['grasp_choice_fold', r['episode']])[:10], 16) % 5 for r in rows])
    out = np.empty_like(labels)
    for fold in range(5):
        mask = folds == fold
        assert mask.any() and (~mask).any()
        assert set(r['episode'] for r, keep in zip(rows, mask, strict=True) if keep).isdisjoint(
            r['episode'] for r, keep in zip(rows, mask, strict=True) if not keep)
        out[mask] = fit(x[~mask], labels[~mask], x[mask]).clip(-1, 1)
    return out, held


def cases(rows, actual, priors, pairs):
    specs = []
    for match in pairs:
        pair_rows = [rows[i] for i in match['indices']]
        a, b = match['indices']
        assert pair_rows[0]['task'] == pair_rows[1]['task'] == match['same_task']
        assert pair_rows[0]['episode'] != pair_rows[1]['episode']
        coords = actual[[a, b]]
        cost = np.square((priors[[a, b], None] - coords) * 7).sum(-1)
        score = (cost[:, 1] - cost[:, 0]) / (2 * .75**2)
        specs.append(dict(windows=[dict(episode_index=r['episode'], task_index=r['task'], frame=r['anchor'], split=r['split'])
                                   for r in pair_rows], candidate_xy=coords.tolist(), pose_logit=score.tolist(),
                          pose_distance=match['pose_distance'], separation_tokens=match['actual_targets_apart_tokens']))
    return specs


def freeze():
    from .probe import tests

    assert not PLAN.exists() and not os.environ.get('CUDA_VISIBLE_DEVICES')
    grid = coordinates().numpy()
    assert np.allclose(grid[3, 9], [(9.5 * 2 / 14) - 1, (3.5 * 2 / 14) - 1])
    label, geometry = read(LABEL), read(GEOM)
    assert label['clean_only'] and not label['Plus_data_read'] and not geometry['used_Plus']
    direction = GEOM.with_name('dataset_pixel_axes.json')
    signs = read(direction)['signs']
    assert signs == [-1, -1]
    tr, xy_tr, _ = joined(label, geometry, 'train')
    va, xy_va, _ = joined(label, geometry, 'validation')
    assert len(tr) == 538 and len(va) == 124 and len({r['episode'] for r in va}) == 71
    assert not {r['episode'] for r in tr} & {r['episode'] for r in va}
    xy_tr, xy_va = xy_tr * signs, xy_va * signs
    locations = clock_clean(tr, xy_tr, va)
    scale = np.maximum(np.std([r['observed_state_and_pose_change'][:8] for r in tr], axis=0), .015)
    available, coverage = {}, {}
    for split, rows, coords, priors in zip(('train', 'validation'), (tr, va), (xy_tr, xy_va), locations, strict=True):
        matches, graph = pair(rows, coords, scale)
        candidates = available[split] = cases(rows, coords, priors, matches)
        task_counts = Counter(m['same_task'] for m in matches)
        coverage[split] = dict(**graph, matched=len(matches), task_counts=dict(sorted(task_counts.items())),
                               episodes=len({w['episode_index'] for p in candidates for w in p['windows']}),
                               pose_only_correct=sum((p['pose_logit'][0]>0) + (p['pose_logit'][1]<0) for p in candidates))
    # Require coverage across tasks for the paired clean readout comparison.
    sufficient = (len(available['train']) >= 100 and len(available['validation']) >= 24
                  and len(coverage['validation']['task_counts']) >= 6)
    files = (Path(__file__), BASE / 'probe.py', BASE / 'PROBE_GPU.sbatch', LABEL, GEOM, direction,
             ROOT / 'dataset_split_v3.json', GEOM.with_name('wrist_readout.py'),
             ROOT / 'alignment/v124_future_noise_medoid/plan.json', ROOT / 'alignment/v143_spatial_grasp_policy/GPU_ENV.sh')
    plan = dict(utc=now(), job=os.environ['SLURM_JOB_ID'], clean_only=True, past_only_pose_features=True,
                pair_iid_note='Distinct events in a split. Multiple events may use the same episode.', cases=available,
                coverage=coverage, independent_validation_fitted_on_training_only=True, qualified_support=sufficient,
                pair_limits=dict(pose_rms=POSE_RADIUS, separation_tokens=[MIN_SEPARATION, MAX_SEPARATION]), tests=tests(),
                sources={str(p): sha(p) for p in files})
    plan['identity_sha256'] = digest(plan)
    write(PLAN, plan)
    print(coverage, sufficient, flush=True)


if __name__ == '__main__':
    freeze()
