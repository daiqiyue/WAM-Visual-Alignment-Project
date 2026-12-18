"""Assess whether an observable, causal readout beats the clean donor clock."""

from collections import defaultdict
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.spatial.transform import Rotation

from research_week_20261204.scene_retrieval_alignment.full_panel import read, sha, write

HERE = Path(__file__).resolve().parent
ARMS = ('clock', 'physical_receiver', 'visual_receiver')


def features(rows, arm, offset):
    lead = np.array([r['lead'] for r in rows], dtype=float)
    if arm == 'clock':
        return lead[:, None]
    hand = np.array([r['hand'] for r in rows])
    previous = np.array([r['previous_hand'] for r in rows])
    anchor = 'visual_receiver' if arm == 'visual_receiver' else 'true_receiver'
    relative = (hand[:,:3]+Rotation.from_rotvec(hand[:,3:6]).apply(offset)
                - np.asarray([r[anchor] for r in rows]))
    aperture = np.abs(hand[:,6]-hand[:,7])
    previous_aperture = np.abs(previous[:,6]-previous[:,7])
    return np.c_[lead, relative, np.linalg.norm(relative[:,:2], axis=1), aperture,
                 aperture-previous_aperture, hand[:,2]-previous[:,2]]


def fit(rows, arm):
    training_arm = 'clock' if arm == 'clock' else 'physical_receiver'
    examples = [r['held_offset'] for r in rows if r['bilateral'] and r['lead'] <= 8]
    if not examples:
        return None
    offset = np.median(examples, axis=0)
    x = features(rows, training_arm, offset)
    y = np.asarray([r['support'] for r in rows], dtype=float)
    if y.min() == y.max():
        return None
    center, scale = x.mean(0), np.maximum(x.std(0), 1e-6)
    design = np.c_[np.ones(len(x)), (x-center)/scale]
    weights = np.where(y>0, .5/y.sum(), .5/(1-y).sum())

    def loss(theta):
        logit = design@theta
        v = np.sum(weights*(np.logaddexp(0, logit)-y*logit)) + .05*(theta[1:]@theta[1:])
        grad = design.T@(weights*(expit(logit)-y))
        grad[1:] += .1*theta[1:]
        return v, grad

    solved = minimize(loss, np.zeros(design.shape[1]), jac=True, method='L-BFGS-B')
    assert solved.success and np.isfinite(solved.x).all()
    return dict(theta=solved.x.tolist(), center=center.tolist(), scale=scale.tolist(), offset=offset.tolist())


def predict(rows, model, arm):
    x = features(rows, arm, model['offset'])
    theta = np.asarray(model['theta'])
    return expit(theta[0]+((x-model['center'])/model['scale'])@theta[1:])


def counts(rows, values, threshold):
    by_episode = defaultdict(list)
    for row, probability in zip(rows,values,strict=True):
        by_episode[row['episode']].append((row,float(probability)))
    events = []
    for episode, items in sorted(by_episode.items()):
        items.sort(key=lambda item:item[0]['frame'])
        positive = [r['frame'] for r,_ in items if r['support']]
        calls = [r for r,p in items if p >= threshold]
        first = calls[0] if calls else None
        events.append(dict(episode=episode, positives=positive, first_alert=first['frame'] if first else None,
                           correct_first=bool(first and first['support']),
                           false_first=bool(first and not first['support'])))
    return dict(episodes=events, positive_episodes=sum(bool(r['positives']) for r in events),
                correct_episodes=sum(r['correct_first'] for r in events),
                false_episodes=sum(r['false_first'] for r in events))


def crossfit(rows, arm):
    ids = sorted({r['episode'] for r in rows})
    predicted = np.zeros(len(rows))
    for fold in range(4):
        held = set(ids[fold::4])
        train = [r for r in rows if r['episode'] not in held]
        val = [i for i,r in enumerate(rows) if r['episode'] in held]
        model = fit(train, arm)
        if model is None:
            return None
        predicted[val] = predict([rows[i] for i in val], model, arm)
    thresholds = np.r_[np.unique(predicted), np.nextafter(predicted.max(), np.inf)]
    acceptable = []
    for threshold in thresholds:
        measures = counts(rows, predicted, threshold)
        if measures['false_episodes'] <= 1:
            acceptable.append((measures['correct_episodes'], float(threshold), measures))
    return max(acceptable, key=lambda candidate:(candidate[0],candidate[1]))[1:]


def run(document):
    rows = [r for r in document['rows'] if r['lead']>0]
    training = [r for r in rows if r['split'] == 'train']
    held = [r for r in rows if r['split'] == 'validation']
    assert training and held and not {r['episode'] for r in training} & {r['episode'] for r in held}
    stats, models, output = {}, {}, {}
    for label, subset in [('train',training),('validation',held)]:
        stats[label] = dict(rows=len(subset), positive=sum(r['support'] for r in subset),
                            episodes=len({r['episode'] for r in subset}),
                            positive_episodes=len({r['episode'] for r in subset if r['support']}),
                            bilateral=sum(r['bilateral'] for r in subset),
                            contact=sum(r['receiver_contact'] for r in subset),
                            predicate=sum(r['predicate'] for r in subset))
    for model_arm in ('clock','physical_receiver'):
        choice = crossfit(training, model_arm)
        model = fit(training, model_arm)
        if choice is None or model is None:
            output[model_arm] = dict(status='insufficient_training_support')
            if model_arm == 'physical_receiver':
                output['visual_receiver'] = dict(status='insufficient_training_support')
            continue
        cutoff, train_metrics = choice
        models[model_arm] = dict(**model, threshold=cutoff, training_oof=train_metrics)
        for arm in (['clock'] if model_arm == 'clock' else ARMS[1:]):
            prob = predict(held, model, arm)
            metrics = counts(held, prob, cutoff)
            truth = np.asarray([row['support'] for row in held],dtype=bool)
            flagged = prob >= cutoff
            output[arm] = dict(status='measured', threshold=cutoff, **metrics,
                               window_true_positive=int((truth & flagged).sum()),
                               window_false_positive=int((~truth & flagged).sum()),
                               probabilities=[dict(episode=r['episode'], frame=r['frame'],
                                                   support=r['support'], probability=float(p))
                                              for r,p in zip(held,prob,strict=True)])
    receiver, clock = output['visual_receiver'], output['clock']
    eligible = (receiver['status']==clock['status']=='measured' and receiver['positive_episodes']>=4
                and receiver['false_episodes']<=1
                and receiver['correct_episodes']>clock['correct_episodes']
                and 4*receiver['correct_episodes']>=3*receiver['positive_episodes'])
    at_open = [r for r in document['rows'] if r['lead']==0]
    return dict(stats=stats, prediction=output, models=models, eligible=eligible,
                scheduled_opening_support={split:dict(rows=sum(r['split']==split for r in at_open),
                    positive=sum(r['split']==split and r['support'] for r in at_open))
                    for split in ('train', 'validation')},
                no_target_release=document['no_target_release'])


def main(out, export):
    out.mkdir()
    audit = read(export/'verified.json')
    assert audit['original_clean'] and audit['plus_training_inputs']==0
    result = {}
    for task in (0,6):
        source = export/f'task_{task}.json'
        assert sha(source)==audit['assets'][str(source)]
        d = run(read(source))
        result[str(task)] = d
        print(task,d['stats'],{a:{k:v for k,v in r.items() if k in ('status','correct_episodes','false_episodes',
                                                                   'positive_episodes')}
                              for a,r in d['prediction'].items()},d['eligible'],flush=True)
    write(out/'verified.json', dict(tasks=result, inputs=sha(export/'verified.json'), plus_training_inputs=0,
                                   contract=sha(HERE/'readout_contract.md')))


if __name__ == '__main__':
    main(*(Path(x).absolute() for x in sys.argv[1:]))
