"""Fit a geometry-dependent donor correction using verified clean transfers."""

from argparse import ArgumentParser
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from research_week_20261204.donor_transfer_prior import rank


HERE = Path(__file__).resolve().parent
TRAIN = rank.HERE / 'train_7580293'
VALIDATION = rank.HERE / 'validation_7580294'
REFERENCE = rank.HERE / 'weights_7580296.json'
MODEL = HERE / 'weights.json'
RESULT = HERE / 'verified.json'
FEATURES = ('initial_cost', 'initial_shift', 'initial_rotation', 'max_total_shift',
            'max_xy_warp_velocity', 'carry_deformation', 'receiver_mismatch')


def vector(candidate):
    return np.array([candidate['features'][name] for name in FEATURES])


def fit(groups, reference):
    base = reference['donor_prior']
    stored_scales = dict(zip(base['fields'], base['scale'], strict=True))
    scale = np.asarray([stored_scales[name] for name in FEATURES])
    assert np.isfinite(scale).all() and (scale > 0).all()
    samples = {}
    for group in groups:
        for candidate in group['candidates']:
            samples.setdefault(candidate['donor'], []).append(vector(candidate))
    center = {donor: np.mean(samples[donor], axis=0) for donor in sorted(samples)}
    indices = {donor: i for i, donor in enumerate(center)}
    offsets, preferred, rejected, weights = [], [], [], []
    for group in groups:
        comparisons = [(a, b) if a['success'] else (b, a)
                       for a, b in combinations(group['candidates'], 2) if a['success'] != b['success']]
        for positive, negative in comparisons:
            favored, disfavored = positive['donor'], negative['donor']
            preferred.append((indices[favored], np.clip((vector(positive)-center[favored])/scale, -3, 3)))
            rejected.append((indices[disfavored], np.clip((vector(negative)-center[disfavored])/scale, -3, 3)))
            offsets.append(rank.score(base, favored, positive['features']) -
                           rank.score(base, disfavored, negative['features']))
            weights.append(1 / len(comparisons))
    favored_ids, favored_vectors = (np.asarray(x) for x in zip(*preferred, strict=True))
    rejected_ids, rejected_vectors = (np.asarray(x) for x in zip(*rejected, strict=True))
    offsets, weights = np.asarray(offsets), np.asarray(weights)
    query_count = round(float(weights.sum()))
    assert query_count == base['discordant_queries'] and np.isclose(weights.sum(), query_count)
    weights /= query_count
    penalty = len(FEATURES) / query_count
    shape = (len(center), len(FEATURES))

    def objective(flat):
        params = flat.reshape(shape)
        z = (offsets + (params[favored_ids] * favored_vectors).sum(axis=1) -
             (params[rejected_ids] * rejected_vectors).sum(axis=1))
        residual = -weights * expit(-z)
        grad = 2 * penalty * params
        np.add.at(grad, favored_ids, residual[:, None] * favored_vectors)
        np.add.at(grad, rejected_ids, -residual[:, None] * rejected_vectors)
        return float(weights @ np.logaddexp(0, -z) + penalty * (flat @ flat)), grad.ravel()

    result = minimize(objective, np.zeros(np.prod(shape)), jac=True, method='L-BFGS-B',
                      options={'gtol': 1e-7, 'ftol': 1e-10})
    assert result.success and np.isfinite(result.x).all()
    params = result.x.reshape(shape)
    return dict(features=list(FEATURES), scale=scale.tolist(), penalty=penalty, comparisons=len(offsets),
                discordant_queries=query_count, initial_loss=objective(np.zeros(np.prod(shape)))[0],
                final_loss=result.fun, donors={str(donor): dict(center=center[donor].tolist(),
                coefficient=params[idx].tolist(), observed_transfers=len(samples[donor]))
                for donor, idx in indices.items()})


def train():
    groups, sources, _ = rank.checked(TRAIN, 'train', 308)
    reference = rank.read(REFERENCE)
    assert reference['sources'] == sources and reference['plus_training_inputs'] == 0
    assert reference['train_ids'] == sorted(group['episode'] for group in groups)
    result = fit(groups, reference)
    output = dict(contextual=result, reference_sha256=rank.sha(REFERENCE), train_ids=reference['train_ids'],
                  training_sources=sources, protocol=rank.sha(HERE / 'protocol.md'), code=rank.sha(Path(__file__)),
                  ranker_code=rank.sha(Path(rank.__file__)), training_coverage=rank.coverage(groups),
                  plus_training_inputs=0)
    assert not MODEL.exists()
    rank.write(MODEL, output)
    print(output['training_coverage'], flush=True)


def contextual_score(model, base, candidate):
    donor = candidate['donor']
    original = rank.score(base, donor, candidate['features'])
    context = model['donors'].get(str(donor))
    if context is None:
        return original
    x = np.clip((vector(candidate)-context['center'])/model['scale'], -3, 3)
    return original + float(x @ np.asarray(context['coefficient']))


def evaluate():
    model, reference = rank.read(MODEL), rank.read(REFERENCE)
    assert model['code'] == rank.sha(Path(__file__)) and model['protocol'] == rank.sha(HERE / 'protocol.md')
    assert model['ranker_code'] == rank.sha(Path(rank.__file__)) and model['reference_sha256'] == rank.sha(REFERENCE)
    assert all(rank.sha(Path(path)) == expected for path, expected in model['training_sources'].items())
    groups, sources, _ = rank.checked(VALIDATION, 'validation', 70)
    assert model['plus_training_inputs'] == 0 and model['contextual']['features'] == list(FEATURES)
    assert set(model['train_ids']).isdisjoint(g['episode'] for g in groups)
    assert all(r['donor'] in model['train_ids'] for g in groups for r in g['candidates'])
    records = []
    for group in groups:
        choices = group['candidates']
        scores = dict(nearest=choices[0], second=choices[1],
                      mean_proposal=next(row for row in choices if row['donor'] == group['mean_donor']))
        for arm in ('geometry', 'donor_prior'):
            scores[arm] = max(choices, key=lambda row: rank.score(reference[arm], row['donor'], row['features']))
        scores['contextual'] = max(choices, key=lambda row: contextual_score(model['contextual'],
                                     reference['donor_prior'], row))
        records.append(dict(task=group['task'], episode=group['episode'], selected={arm:
                            {key: row[key] for key in ('donor', 'success', 'steps', 'action_sha256')}
                            for arm, row in scores.items()}))
    counts = {arm: sum(r['selected'][arm]['success'] for r in records) for arm in records[0]['selected']}
    comparisons = {}
    for arm in counts.keys()-{'contextual'}:
        delta = [(r['episode'], r['selected']['contextual']['success']-r['selected'][arm]['success']) for r in records]
        comparisons[arm] = dict(gains=sorted(e for e, d in delta if d == 1),
                                losses=sorted(e for e, d in delta if d == -1))
    assert [counts[k] for k in ('nearest','second','mean_proposal','geometry','donor_prior')] == [53,56,56,55,57]
    passes = counts['contextual'] >= 58 and counts['contextual'] > max(counts[k] for k in (
        'second', 'mean_proposal', 'donor_prior')) and len(comparisons['nearest']['losses']) <= 2
    assert not RESULT.exists()
    rank.write(RESULT, dict(scores=counts, comparisons=comparisons, eligible=passes, rows=records,
                            sources=sources, weights=rank.sha(MODEL), coverage=rank.coverage(groups),
                            new_rollouts=0, plus_training_inputs=0))
    print(counts, 'eligible', passes, 'nearest paired changes', comparisons['nearest'], flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('fit', 'evaluate'))
    stages = {'fit': train, 'evaluate': evaluate}
    stages[parser.parse_args().stage]()
