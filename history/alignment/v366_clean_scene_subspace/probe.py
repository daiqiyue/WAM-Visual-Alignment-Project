"""Test removal of across-scene appearance directions learned from original clean sites."""

from argparse import ArgumentParser
from collections import defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parent
ALIGN = BASE.parent
SITE_PLAN = ALIGN / 'v360_cross_scene_object_identity/plan.json'
BANK = ALIGN / 'v362_native_scene_invariance/GPU_7235644_references'
AUDIT = BANK.parent / 'verified_references.json'
PLAN = BASE / 'plan.json'
RANKS = (1, 2)


def read(path):
    return json.loads(path.read_text())


def hash_file(path):
    return sha256(path.read_bytes()).hexdigest()


def save_new(path, result):
    with path.open('x') as file:
        json.dump(result, file, indent=2)
        file.write('\n')


def observations(split, sites):
    with np.load(BANK / f'{split}.npz', allow_pickle=False) as record:
        ids = record['ids'].tolist()
        features = record['vectors'].astype(np.float64)
    assert len(ids) == len(set(ids)) == {'train': 213, 'validation': 37}[split]
    assert features.shape == (len(ids), 2048) and np.isfinite(features).all()
    chosen = [sites[i] for i in ids]
    assert all(r['window']['split'] == split and r['view'] == 'wrist_image' for r in chosen)
    return ids, features, chosen


def freeze():
    proof = read(BANK / 'completed.json')
    assert proof['optimized_steps'] == proof['plus_inputs'] == proof['new_rollouts'] == 0
    for artifact in proof['artifacts'].values():
        assert hash_file(Path(artifact['path'])) == artifact['sha256']
    paths = (SITE_PLAN, AUDIT, BANK / 'completed.json', BANK / 'train.npz', BANK / 'validation.npz', Path(__file__))
    save_new(PLAN, dict(utc=datetime.now(timezone.utc).isoformat(), ranks=RANKS, clean_only=True,
                        features='Frozen original first action-memory wrist current pooled object representations',
                        design='Equal episode mean within object/scene cell, then equal scene means per object',
                        candidate='Scene residual directions after preserving clean object centroid span',
                        controls=['native', 'object-span-preserving total variance projection'],
                        evaluation='Cosine nearest object prototype using training exemplars outside the query scene',
                        screen='Advance only if mean episode-weighted accuracy gains >= 2 pp vs native, '
                               'mean margin gains > 0 vs both native and rank-matched control',
                        sources={str(path): hash_file(path) for path in paths}))


def group_means(features, labels):
    groups = defaultdict(list)
    for value, label in zip(features, labels, strict=True):
        groups[label].append(value)
    return {key: np.mean(values, axis=0) for key, values in groups.items()}


def fit(features, rows):
    by_episode = group_means(features, [(r['kind'], r['scene'], r['window']['episode_index']) for r in rows])
    cells = group_means(by_episode.values(), [(kind, scene) for kind, scene, _ in by_episode])
    objects = group_means(cells.values(), [kind for kind, _ in cells])
    assert len(objects) == 4 and all(sum(k == kind for k, _ in cells) >= 2 for kind in objects)
    values = np.stack(list(objects.values()))
    _, _, right = np.linalg.svd(values, full_matrices=False)
    keep = right[:len(objects)]
    np.testing.assert_allclose(keep @ keep.T, np.eye(len(objects)), atol=1e-10)

    def directions(residual):
        residual = residual - residual @ keep.T @ keep
        _, strength, modes = np.linalg.svd(residual, full_matrices=False)
        assert strength[max(RANKS) - 1] > 1e-8
        np.testing.assert_allclose(keep @ modes[:max(RANKS)].T, 0, atol=1e-10)
        return modes[:max(RANKS)], strength[:max(RANKS)]

    across = np.stack([feat - objects[kind] for (kind, _), feat in cells.items()])
    total = np.stack(list(by_episode.values()))
    total = total - total.mean(axis=0)
    return objects, cells, len(by_episode), directions(across), directions(total)


def remove(features, basis):
    adjusted = features - features @ basis.T @ basis
    assert np.isfinite(adjusted).all()
    return adjusted


def evaluate(features, rows, cells, bases):
    outcomes = []
    for query, row in zip(features, rows, strict=True):
        outside = [(kind, vector) for (kind, scene), vector in cells.items() if scene != row['scene']]
        prototypes = group_means([vec for _, vec in outside], [kind for kind, _ in outside])
        assert len(prototypes) == 4 and row['kind'] in prototypes
        labels = list(prototypes)
        matrix = np.stack(list(prototypes.values()))
        outcome = {'episode': row['window']['episode_index'], 'object': row['kind'], 'scene': row['scene']}
        for name, basis in bases.items():
            q, m = remove(query, basis), remove(matrix, basis)
            sim = (m @ q) / (np.linalg.norm(m, axis=1) * np.linalg.norm(q))
            index = labels.index(row['kind'])
            outcome[name] = [int(index == np.argmax(sim)), float(sim[index] - np.max(np.delete(sim, index)))]
        outcomes.append(outcome)
    return outcomes


def run():
    p = read(PLAN)
    assert p['clean_only'] and p['ranks'] == list(RANKS)
    assert all(hash_file(Path(f)) == h for f, h in p['sources'].items())
    sites = read(SITE_PLAN)['object_sites']
    train_ids, tr, tr_rows = observations('train', sites)
    test_ids, te, te_rows = observations('validation', sites)
    assert not set(train_ids) & set(test_ids)
    _, cells, episode_cells, (scene, scene_strength), (total, total_strength) = fit(tr, tr_rows)
    bases = {'native': scene[:0]}
    for rank in RANKS:
        bases.update({f'scene_rank{rank}': scene[:rank], f'total_rank{rank}': total[:rank]})
    details = evaluate(te, te_rows, cells, bases)
    metrics = {}
    for name in bases:
        by_episode = group_means([x[name] for x in details], [r['episode'] for r in details])
        acc, margin = np.mean(list(by_episode.values()), axis=0)
        metrics[name] = dict(accuracy=float(acc), cosine_margin=float(margin), sites_correct=sum(r[name][0] for r in details))
    reference = metrics['native']
    selected = []
    for rank in RANKS:
        a, b = (metrics[f'{m}_rank{rank}'] for m in ('scene', 'total'))
        if a['accuracy'] >= reference['accuracy'] + .02 and a['cosine_margin'] > max(reference['cosine_margin'], b['cosine_margin']):
            selected.append(rank)
    report = dict(utc=datetime.now(timezone.utc).isoformat(), plan_sha256=hash_file(PLAN),
                  train_sites=len(tr), train_episodes=len({r['window']['episode_index'] for r in tr_rows}),
                  train_episode_cells=episode_cells, object_scene_cells=[list(k) for k in cells],
                  validation_sites=len(te), validation_episodes=len({r['episode'] for r in details}),
                  scene_singular_values=scene_strength.tolist(), total_singular_values=total_strength.tolist(),
                  metrics=metrics, qualifying_ranks=selected, sample_detail=details, plus_inputs=0, policy_rollouts=0)
    save_new(BASE / 'verified.json', report)
    print(metrics, 'qualifying_ranks', selected, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('freeze', 'run'))
    {'freeze': freeze, 'run': run}[parser.parse_args().stage]()
